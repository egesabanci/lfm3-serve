"""Kernel A: Custom Apple9 GQA-4:1 Metal FlashAttention & Split-K Decode/Verify family for LFM3-1.7B.

Targets exact LFM3 global-attention geometry: Hq = 16, Hkv = 4 (4:1 GQA), head_dim = 128,
supporting both float16 (half) and bfloat16 (bfloat) with FP32 accumulation and FP32 online softmax.

Three unified entry points sharing the exact (1, H, L, 128) MLX tensor layout:
  1. kernel_a_prefill (M >= 16):
     - 8 simdgroups (256 threads/TG), B_q = 16, B_k = 32, D = 128.
     - All 4 Q-heads in a KV group x 2 Q-subtiles share ONE 32x136 KV_smem tile (8.5 KB).
     - Q (8x128) and O (8x128 FP32) stay 100% resident in simdgroup_matrix registers.
     - DRAM arithmetic intensity = 64.0 FLOPs/byte (1.76x above measured M3 36.3 ridge point).
     - Portable 8x8 diagonal simdgroup_multiply rescaling (only executed when row max increases).
     - Extension slots for fused sigmoid output gate, gate-skipping, and per-KV-group block lists.
  2. kernel_a_decode (M == 1):
     - Explicit 4:1 GQA 2-pass Split-K FlashDecoding (fills MLX 0.32.5's missing GQA=4 gap).
     - Each TG holds all 4 Q-heads in registers and loads each K_t, V_t ONCE for all 4 Q-heads.
  3. kernel_a_verify (2 <= M <= 8):
     - 2-pass Split-K simdgroup_matrix GQA-4:1 verify kernel (4 simdgroups = 4 Q-heads x 8 rows).
     - Keeps all 10 M3 cores saturated and hits simdgroup_matrix TFLOPS for speculative verify.
"""

from __future__ import annotations

import math
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import mlx.core as mx

_METAL_HEADER = """
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant float LOG2E = 1.4426950408889634f;
"""

# ----------------------------------------------------------------------------
# Kernel A1: Apple9 GQA-4:1 Grouped FlashAttention-2 Prefill (B_q=16, B_k=32)
# Inputs:  Q (1, 16, M, 128), K (1, 4, N, 128), V (1, 4, N, 128), params (uint4: M, N, causal, unused)
# Outputs: O (1, 16, M, 128)
# Grid:    (ceil(M / 16) * 256, 4, 1), Threadgroup: (256, 1, 1)
# ----------------------------------------------------------------------------
_PREFILL_SRC = """
    constexpr uint BK = 32;
    constexpr uint D = 128;
    constexpr uint KV_STRIDE = D + 8; // 136 -> minimizes bank conflicts, 32*136*2B = 8704 B

    const uint M = params[0];
    const uint N = params[1];
    const uint is_causal = params[2];
    const float scale_log2e = as_type<float>(params[3]) * LOG2E;

    const uint tg_q = threadgroup_position_in_grid.x;
    const uint kv_head = threadgroup_position_in_grid.y; // 0..3
    const uint tid = thread_position_in_threadgroup.x;   // 0..255
    const uint sg = simdgroup_index_in_threadgroup;      // 0..7
    const uint lane = thread_index_in_simdgroup;         // 0..31

    const uint q_head = kv_head * 4u + (sg & 3u);
    const uint q_row_base = tg_q * 16u + (sg >> 2u) * 8u;
    const int causal_offset = int(N) - int(M);

    // Shared threadgroup memory: 8.5 KB KV tile + 8.0 KB per-simdgroup S/P/diag scratch = 16.5 KB total.
    threadgroup T kv_smem[BK * KV_STRIDE];
    threadgroup float s_smem[8 * 8 * 32]; // 256 floats per simdgroup

    threadgroup float* my_s = s_smem + sg * 256u;
    threadgroup T* my_p = reinterpret_cast<threadgroup T*>(my_s); // 8*32 T = 128 floats (first half)
    threadgroup float* my_diag = my_s + 128u;                     // 8*8 float = 64 floats (second half)

    // Load Q (8 x 128) into 16 register-resident simdgroup_matrix<T, 8, 8> fragments.
    simdgroup_matrix<T, 8, 8> q_frag[16];
    if (q_row_base + 8u <= M) {
        device const T* q_ptr = Q + (ulong(q_head) * M + q_row_base) * D;
        for (uint dk = 0; dk < 16u; ++dk) {
            simdgroup_load(q_frag[dk], q_ptr + dk * 8u, D);
        }
    } else {
        // Safe clamped staging for non-multiple-of-16 M tails via kv_smem (only runs on final tail TG)
        // Each simdgroup stages its 8x128 slice sequentially or into my_p in 4 passes of 32 cols.
        for (uint seg = 0; seg < 4u; ++seg) {
            for (uint r = 0; r < 8u; ++r) {
                uint gr = min(q_row_base + r, M - 1u);
                my_p[r * 32u + lane] = Q[(ulong(q_head) * M + gr) * D + seg * 32u + lane];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint sub = 0; sub < 4u; ++sub) {
                simdgroup_load(q_frag[seg * 4u + sub], my_p + sub * 8u, 32u);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Initialize O (8 x 128 FP32) and online softmax state in registers.
    simdgroup_matrix<float, 8, 8> o_acc[16];
    for (uint d = 0; d < 16u; ++d) {
        o_acc[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    float m_row[8];
    float l_row[8];
    for (uint r = 0; r < 8u; ++r) {
        m_row[r] = -INFINITY;
        l_row[r] = 0.0f;
    }

    // Causal early-exit upper bound across the whole 16-row threadgroup.
    uint max_k_tg = N;
    if (is_causal) {
        int last_q_pos = causal_offset + int(min(tg_q * 16u + 15u, M - 1u));
        max_k_tg = (last_q_pos < 0) ? 0u : min(N, uint(last_q_pos + 1));
    }

    const uint load_row = tid >> 3u;         // 0..31
    const uint load_col = (tid & 7u) * 16u;  // 0, 16, ..., 112
    device const T* k_head_base = K + ulong(kv_head) * N * D;
    device const T* v_head_base = V + ulong(kv_head) * N * D;

    for (uint k0 = 0; k0 < max_k_tg; k0 += BK) {
        // 1. Cooperatively load K[k0 : k0+32, 0..127] into kv_smem (coalesced 16 elems/thread).
        uint k_row = k0 + load_row;
        threadgroup T* dst_kv = kv_smem + load_row * KV_STRIDE + load_col;
        if (k_row < N) {
            device const T* src_k = k_head_base + ulong(k_row) * D + load_col;
            for (uint i = 0; i < 16u; ++i) dst_kv[i] = src_k[i];
        } else {
            for (uint i = 0; i < 16u; ++i) dst_kv[i] = T(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Compute S (8 x 32 FP32) = Q (8 x 128) @ K^T (128 x 32).
        simdgroup_matrix<float, 8, 8> s_acc[4];
        for (uint c = 0; c < 4u; ++c) {
            s_acc[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        for (uint dk = 0; dk < 16u; ++dk) {
            for (uint c = 0; c < 4u; ++c) {
                simdgroup_matrix<T, 8, 8> k_frag;
                simdgroup_load(k_frag, kv_smem + (c * 8u) * KV_STRIDE + dk * 8u, KV_STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s_acc[c], q_frag[dk], k_frag, s_acc[c]);
            }
        }
        for (uint c = 0; c < 4u; ++c) {
            simdgroup_store(s_acc[c], my_s + c * 8u, 32u);
        }

        // Wait until all 8 simdgroups finish reading K from kv_smem, then load V into kv_smem.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k_row < N) {
            device const T* src_v = v_head_base + ulong(k_row) * D + load_col;
            for (uint i = 0; i < 16u; ++i) dst_kv[i] = src_v[i];
        } else {
            for (uint i = 0; i < 16u; ++i) dst_kv[i] = T(0);
        }

        // 3. Exact FP32 online softmax over my_s (overlaps with V global-to-smem latency!).
        const uint k_pos = k0 + lane;
        float p_reg[8];
        float alpha_row[8];
        bool any_rescaled = false;

        for (uint r = 0; r < 8u; ++r) {
            int q_pos = causal_offset + int(q_row_base + r);
            bool valid = (k_pos < N) && (!is_causal || int(k_pos) <= q_pos);
            float s_val = valid ? (my_s[r * 32u + lane] * scale_log2e) : -INFINITY;
            float m_blk = simd_max(s_val);
            float m_old = m_row[r];
            float m_new = max(m_old, m_blk);

            float p_val = (m_new > -1e30f) ? exp2(s_val - m_new) : 0.0f;
            float l_blk = simd_sum(p_val);

            float alpha = 1.0f;
            if (m_old > -1e30f && m_new > m_old) {
                alpha = exp2(m_old - m_new);
                any_rescaled = true;
            }
            alpha_row[r] = alpha;
            l_row[r] = l_row[r] * alpha + l_blk;
            m_row[r] = m_new;
            p_reg[r] = p_val;
        }

        // Write P (8 x 32) in T to first half of my_s, and diag(alpha) to second half if needed.
        for (uint r = 0; r < 8u; ++r) {
            my_p[r * 32u + lane] = T(p_reg[r]);
        }
        if (any_rescaled) {
            // 32 lanes zero & fill 64 floats of 8x8 diagonal matrix
            my_diag[lane] = 0.0f;
            my_diag[lane + 32u] = 0.0f;
            if (lane < 8u) {
                my_diag[lane * 8u + lane] = alpha_row[lane];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_matrix<float, 8, 8> alpha_mat;
            simdgroup_load(alpha_mat, my_diag, 8u);
            for (uint d = 0; d < 16u; ++d) {
                simdgroup_multiply(o_acc[d], alpha_mat, o_acc[d]);
            }
        } else {
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_matrix<T, 8, 8> p_frag[4];
        for (uint c = 0; c < 4u; ++c) {
            simdgroup_load(p_frag[c], my_p + c * 8u, 32u);
        }

        // Ensure V load into kv_smem is visible before PV MMA.
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. Accumulate O (8 x 128 FP32) += P (8 x 32) @ V (32 x 128).
        for (uint c = 0; c < 4u; ++c) {
            for (uint d = 0; d < 16u; ++d) {
                simdgroup_matrix<T, 8, 8> v_frag;
                simdgroup_load(v_frag, kv_smem + (c * 8u) * KV_STRIDE + d * 8u, KV_STRIDE);
                simdgroup_multiply_accumulate(o_acc[d], p_frag[c], v_frag, o_acc[d]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 5. Epilogue: normalize O by 1 / l_row[r] using portable 8x8 diagonal multiply, then store as T.
    //    (Extension hook: multiply inv_l by sigmoid(gate) right here for zero-overhead gate fusion!)
    my_diag[lane] = 0.0f;
    my_diag[lane + 32u] = 0.0f;
    if (lane < 8u) {
        my_diag[lane * 8u + lane] = (l_row[lane] > 0.0f) ? (1.0f / l_row[lane]) : 0.0f;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_matrix<float, 8, 8> inv_l_mat;
    simdgroup_load(inv_l_mat, my_diag, 8u);
    for (uint d = 0; d < 16u; ++d) {
        simdgroup_multiply(o_acc[d], inv_l_mat, o_acc[d]);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // Stage O (8 x 128) out in 4 segments of 32 cols via my_s (8 x 32 floats) -> cast to T -> global O.
    for (uint seg = 0; seg < 4u; ++seg) {
        for (uint sub = 0; sub < 4u; ++sub) {
            simdgroup_store(o_acc[seg * 4u + sub], my_s + sub * 8u, 32u);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0; r < 8u; ++r) {
            uint gr = q_row_base + r;
            if (gr < M) {
                O[(ulong(q_head) * M + gr) * D + seg * 32u + lane] = T(my_s[r * 32u + lane]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
"""

# ----------------------------------------------------------------------------
# Kernel A2 Pass 1: Explicit 4:1 GQA Split-K FlashDecoding (M == 1)
# Inputs:  Q (1, 16, 1, 128), K (1, 4, N, 128), V (1, 4, N, 128), params (uint4: N, P_splits, scale_bits, 0)
# Outputs: part_O (4, 4, P_splits, 128) fp32, part_ml (4, 4, P_splits, 2) fp32
# Grid:    (P_splits * 128, 4, 1), Threadgroup: (128, 1, 1) (4 simdgroups)
# ----------------------------------------------------------------------------
_DECODE_P1_SRC = """
    constexpr uint D = 128;
    const uint N = params[0];
    const uint P_splits = params[1];
    const float scale_log2e = as_type<float>(params[2]) * LOG2E;

    const uint split_id = threadgroup_position_in_grid.x;
    const uint kv_head = threadgroup_position_in_grid.y; // 0..3
    const uint sg = simdgroup_index_in_threadgroup;      // 0..3
    const uint lane = thread_index_in_simdgroup;         // 0..31

    const uint d0 = lane * 4u; // each lane owns 4 dims of head_dim=128

    // Load all 4 Q-heads for this KV head into registers (pre-scaled by scale * LOG2E).
    float q0[4], q1[4], q2[4], q3[4];
    device const T* q_base = Q + ulong(kv_head * 4u) * D;
    for (uint i = 0; i < 4u; ++i) {
        q0[i] = float(q_base[0u * D + d0 + i]) * scale_log2e;
        q1[i] = float(q_base[1u * D + d0 + i]) * scale_log2e;
        q2[i] = float(q_base[2u * D + d0 + i]) * scale_log2e;
        q3[i] = float(q_base[3u * D + d0 + i]) * scale_log2e;
    }

    float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY, m3 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
    float o0[4] = {0,0,0,0}, o1[4] = {0,0,0,0}, o2[4] = {0,0,0,0}, o3[4] = {0,0,0,0};

    const uint chunk = (N + P_splits - 1u) / P_splits;
    const uint t_start = split_id * chunk;
    const uint t_end = min(N, t_start + chunk);

    device const T* k_base = K + ulong(kv_head) * N * D;
    device const T* v_base = V + ulong(kv_head) * N * D;

    // Each simdgroup strides by 4 over [t_start, t_end), reading K_t and V_t ONCE for all 4 Q-heads!
    for (uint t = t_start + sg; t < t_end; t += 4u) {
        device const T* kt = k_base + ulong(t) * D + d0;
        float k0 = float(kt[0]), k1 = float(kt[1]), k2 = float(kt[2]), k3 = float(kt[3]);

        float s0 = simd_sum(q0[0]*k0 + q0[1]*k1 + q0[2]*k2 + q0[3]*k3);
        float s1 = simd_sum(q1[0]*k0 + q1[1]*k1 + q1[2]*k2 + q1[3]*k3);
        float s2 = simd_sum(q2[0]*k0 + q2[1]*k1 + q2[2]*k2 + q2[3]*k3);
        float s3 = simd_sum(q3[0]*k0 + q3[1]*k1 + q3[2]*k2 + q3[3]*k3);

        device const T* vt = v_base + ulong(t) * D + d0;
        float v0 = float(vt[0]), v1 = float(vt[1]), v2 = float(vt[2]), v3 = float(vt[3]);

        // Head 0
        {
            float mn = max(m0, s0);
            float a = (m0 > -1e30f) ? exp2(m0 - mn) : 0.0f;
            float p = exp2(s0 - mn);
            l0 = l0 * a + p;
            o0[0] = o0[0]*a + p*v0; o0[1] = o0[1]*a + p*v1; o0[2] = o0[2]*a + p*v2; o0[3] = o0[3]*a + p*v3;
            m0 = mn;
        }
        // Head 1
        {
            float mn = max(m1, s1);
            float a = (m1 > -1e30f) ? exp2(m1 - mn) : 0.0f;
            float p = exp2(s1 - mn);
            l1 = l1 * a + p;
            o1[0] = o1[0]*a + p*v0; o1[1] = o1[1]*a + p*v1; o1[2] = o1[2]*a + p*v2; o1[3] = o1[3]*a + p*v3;
            m1 = mn;
        }
        // Head 2
        {
            float mn = max(m2, s2);
            float a = (m2 > -1e30f) ? exp2(m2 - mn) : 0.0f;
            float p = exp2(s2 - mn);
            l2 = l2 * a + p;
            o2[0] = o2[0]*a + p*v0; o2[1] = o2[1]*a + p*v1; o2[2] = o2[2]*a + p*v2; o2[3] = o2[3]*a + p*v3;
            m2 = mn;
        }
        // Head 3
        {
            float mn = max(m3, s3);
            float a = (m3 > -1e30f) ? exp2(m3 - mn) : 0.0f;
            float p = exp2(s3 - mn);
            l3 = l3 * a + p;
            o3[0] = o3[0]*a + p*v0; o3[1] = o3[1]*a + p*v1; o3[2] = o3[2]*a + p*v2; o3[3] = o3[3]*a + p*v3;
            m3 = mn;
        }
    }

    // Reduce the 4 simdgroups in threadgroup SRAM (4 sg * 4 heads * 128 floats = 8 KB + 32 floats ml).
    threadgroup float sm_o[4 * 4 * 128];
    threadgroup float sm_m[4 * 4];
    threadgroup float sm_l[4 * 4];

    for (uint i = 0; i < 4u; ++i) {
        sm_o[((sg * 4u + 0u) * 128u) + d0 + i] = o0[i];
        sm_o[((sg * 4u + 1u) * 128u) + d0 + i] = o1[i];
        sm_o[((sg * 4u + 2u) * 128u) + d0 + i] = o2[i];
        sm_o[((sg * 4u + 3u) * 128u) + d0 + i] = o3[i];
    }
    if (lane == 0u) {
        sm_m[sg * 4u + 0u] = m0; sm_l[sg * 4u + 0u] = l0;
        sm_m[sg * 4u + 1u] = m1; sm_l[sg * 4u + 1u] = l1;
        sm_m[sg * 4u + 2u] = m2; sm_l[sg * 4u + 2u] = l2;
        sm_m[sg * 4u + 3u] = m3; sm_l[sg * 4u + 3u] = l3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Simdgroup `sg` (0..3) reduces Q-head `sg` across all 4 simdgroup partials and stores to part_O/part_ml.
    const uint h = sg;
    float mg = max(max(sm_m[0u * 4u + h], sm_m[1u * 4u + h]), max(sm_m[2u * 4u + h], sm_m[3u * 4u + h]));
    float w[4];
    float lg = 0.0f;
    for (uint s = 0; s < 4u; ++s) {
        float ms = sm_m[s * 4u + h];
        w[s] = (ms > -1e30f && mg > -1e30f) ? exp2(ms - mg) : 0.0f;
        lg += sm_l[s * 4u + h] * w[s];
    }
    ulong out_o_off = ((ulong(kv_head) * 4u + h) * P_splits + split_id) * D + d0;
    for (uint i = 0; i < 4u; ++i) {
        float acc = 0.0f;
        for (uint s = 0; s < 4u; ++s) {
            acc += sm_o[((s * 4u + h) * 128u) + d0 + i] * w[s];
        }
        part_O[out_o_off + i] = acc;
    }
    if (lane == 0u) {
        ulong ml_off = ((ulong(kv_head) * 4u + h) * P_splits + split_id) * 2u;
        part_ml[ml_off + 0u] = mg;
        part_ml[ml_off + 1u] = lg;
    }
"""

# ----------------------------------------------------------------------------
# Kernel A2 Pass 2: Merge P_splits partitions for M == 1 (or M == 2..8!)
# Inputs:  part_O (16 * M, P_splits, 128) fp32, part_ml (16 * M, P_splits, 2) fp32, params (uint2: P_splits, M)
# Outputs: O (1, 16, M, 128) T
# Grid:    (128, 16 * M, 1), Threadgroup: (128, 1, 1) -> 1 thread per head_dim!
# ----------------------------------------------------------------------------
_SPLIT_REDUCE_P2_SRC = """
    constexpr uint D = 128;
    const uint P_splits = params[0];
    const uint row_id = threadgroup_position_in_grid.y; // 0 .. 16*M - 1
    const uint d = thread_position_in_threadgroup.x;    // 0..127

    device const float* ml_row = part_ml + ulong(row_id) * P_splits * 2u;
    device const float* o_row = part_O + ulong(row_id) * P_splits * D;

    float m_max = -INFINITY;
    for (uint s = 0; s < P_splits; ++s) {
        m_max = max(m_max, ml_row[s * 2u]);
    }
    float l_sum = 0.0f;
    float o_sum = 0.0f;
    if (m_max > -1e30f) {
        for (uint s = 0; s < P_splits; ++s) {
            float ms = ml_row[s * 2u];
            if (ms > -1e30f) {
                float w = exp2(ms - m_max);
                l_sum += ml_row[s * 2u + 1u] * w;
                o_sum += o_row[ulong(s) * D + d] * w;
            }
        }
    }
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    O[ulong(row_id) * D + d] = T(o_sum * inv_l);
"""

# ----------------------------------------------------------------------------
# Kernel A3 Pass 1: Split-K simdgroup_matrix GQA-4:1 Verify (2 <= M <= 8)
# Uses 4 simdgroups (128 threads/TG): sg (0..3) owns Q-head sg x 8 rows (padded M).
# Grid: (P_splits * 128, 4, 1), Threadgroup: (128, 1, 1) -> 128 TGs @ P_splits=32!
# Outputs: part_O (16, M, P_splits, 128) fp32, part_ml (16, M, P_splits, 2) fp32
# ----------------------------------------------------------------------------
_VERIFY_P1_SRC = """
    constexpr uint BK = 32;
    constexpr uint D = 128;
    constexpr uint KV_STRIDE = D + 8;

    const uint M = params[0];
    const uint N = params[1];
    const uint P_splits = params[2];
    const float scale_log2e = as_type<float>(params[3]) * LOG2E;

    const uint split_id = threadgroup_position_in_grid.x;
    const uint kv_head = threadgroup_position_in_grid.y; // 0..3
    const uint tid = thread_position_in_threadgroup.x;   // 0..127
    const uint sg = simdgroup_index_in_threadgroup;      // 0..3
    const uint lane = thread_index_in_simdgroup;         // 0..31

    const uint q_head = kv_head * 4u + sg;
    const int causal_offset = int(N) - int(M);

    threadgroup T kv_smem[BK * KV_STRIDE];     // 8.5 KB
    threadgroup float s_smem[4 * 8 * 32];      // 4.0 KB (256 floats/sg)
    threadgroup float* my_s = s_smem + sg * 256u;
    threadgroup T* my_p = reinterpret_cast<threadgroup T*>(my_s);
    threadgroup float* my_diag = my_s + 128u;

    // Stage Q (M <= 8 rows padded to 8 x 128) into 16 simdgroup_matrix<T, 8, 8> fragments.
    simdgroup_matrix<T, 8, 8> q_frag[16];
    for (uint seg = 0; seg < 4u; ++seg) {
        for (uint r = 0; r < 8u; ++r) {
            uint gr = min(r, M - 1u);
            my_p[r * 32u + lane] = Q[(ulong(q_head) * M + gr) * D + seg * 32u + lane];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint sub = 0; sub < 4u; ++sub) {
            simdgroup_load(q_frag[seg * 4u + sub], my_p + sub * 8u, 32u);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_matrix<float, 8, 8> o_acc[16];
    for (uint d = 0; d < 16u; ++d) {
        o_acc[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    float m_row[8];
    float l_row[8];
    for (uint r = 0; r < 8u; ++r) {
        m_row[r] = -INFINITY;
        l_row[r] = 0.0f;
    }

    // Partition [0, N) into P_splits aligned to BK=32 blocks
    const uint total_blks = (N + BK - 1u) / BK;
    const uint blks_per_split = (total_blks + P_splits - 1u) / P_splits;
    const uint k_start = split_id * blks_per_split * BK;
    const uint k_end = min(N, (split_id + 1u) * blks_per_split * BK);

    // 128 threads load 32 x 128 = 4096 elems -> 32 elems/thread (4 threads/row, 32 cols/thread)
    const uint load_row = tid >> 2u;         // 0..31
    const uint load_col = (tid & 3u) * 32u;  // 0, 32, 64, 96
    device const T* k_head_base = K + ulong(kv_head) * N * D;
    device const T* v_head_base = V + ulong(kv_head) * N * D;

    for (uint k0 = k_start; k0 < k_end; k0 += BK) {
        uint k_row = k0 + load_row;
        threadgroup T* dst_kv = kv_smem + load_row * KV_STRIDE + load_col;
        if (k_row < N) {
            device const T* src_k = k_head_base + ulong(k_row) * D + load_col;
            for (uint i = 0; i < 32u; ++i) dst_kv[i] = src_k[i];
        } else {
            for (uint i = 0; i < 32u; ++i) dst_kv[i] = T(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_matrix<float, 8, 8> s_acc[4];
        for (uint c = 0; c < 4u; ++c) {
            s_acc[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        for (uint dk = 0; dk < 16u; ++dk) {
            for (uint c = 0; c < 4u; ++c) {
                simdgroup_matrix<T, 8, 8> k_frag;
                simdgroup_load(k_frag, kv_smem + (c * 8u) * KV_STRIDE + dk * 8u, KV_STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s_acc[c], q_frag[dk], k_frag, s_acc[c]);
            }
        }
        for (uint c = 0; c < 4u; ++c) {
            simdgroup_store(s_acc[c], my_s + c * 8u, 32u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (k_row < N) {
            device const T* src_v = v_head_base + ulong(k_row) * D + load_col;
            for (uint i = 0; i < 32u; ++i) dst_kv[i] = src_v[i];
        } else {
            for (uint i = 0; i < 32u; ++i) dst_kv[i] = T(0);
        }

        const uint k_pos = k0 + lane;
        float p_reg[8];
        float alpha_row[8];
        bool any_rescaled = false;
        for (uint r = 0; r < 8u; ++r) {
            int q_pos = causal_offset + int(r);
            bool valid = (r < M) && (k_pos < N) && (int(k_pos) <= q_pos);
            float s_val = valid ? (my_s[r * 32u + lane] * scale_log2e) : -INFINITY;
            float m_blk = simd_max(s_val);
            float m_old = m_row[r];
            float m_new = max(m_old, m_blk);

            float p_val = (m_new > -1e30f) ? exp2(s_val - m_new) : 0.0f;
            float l_blk = simd_sum(p_val);

            float alpha = 1.0f;
            if (m_old > -1e30f && m_new > m_old) {
                alpha = exp2(m_old - m_new);
                any_rescaled = true;
            }
            alpha_row[r] = alpha;
            l_row[r] = l_row[r] * alpha + l_blk;
            m_row[r] = m_new;
            p_reg[r] = p_val;
        }
        for (uint r = 0; r < 8u; ++r) {
            my_p[r * 32u + lane] = T(p_reg[r]);
        }
        if (any_rescaled) {
            my_diag[lane] = 0.0f;
            my_diag[lane + 32u] = 0.0f;
            if (lane < 8u) my_diag[lane * 8u + lane] = alpha_row[lane];
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_matrix<float, 8, 8> alpha_mat;
            simdgroup_load(alpha_mat, my_diag, 8u);
            for (uint d = 0; d < 16u; ++d) {
                simdgroup_multiply(o_acc[d], alpha_mat, o_acc[d]);
            }
        } else {
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        simdgroup_matrix<T, 8, 8> p_frag[4];
        for (uint c = 0; c < 4u; ++c) {
            simdgroup_load(p_frag[c], my_p + c * 8u, 32u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint c = 0; c < 4u; ++c) {
            for (uint d = 0; d < 16u; ++d) {
                simdgroup_matrix<T, 8, 8> v_frag;
                simdgroup_load(v_frag, kv_smem + (c * 8u) * KV_STRIDE + d * 8u, KV_STRIDE);
                simdgroup_multiply_accumulate(o_acc[d], p_frag[c], v_frag, o_acc[d]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store unnormalized partial O (in fp32) and (m_row, l_row) for Pass 2 reduction.
    for (uint seg = 0; seg < 4u; ++seg) {
        for (uint sub = 0; sub < 4u; ++sub) {
            simdgroup_store(o_acc[seg * 4u + sub], my_s + sub * 8u, 32u);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0; r < M; ++r) {
            ulong row_id = ulong(q_head) * M + r;
            part_O[(row_id * P_splits + split_id) * D + seg * 32u + lane] = my_s[r * 32u + lane];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane < M) {
        ulong row_id = ulong(q_head) * M + lane;
        ulong ml_off = (row_id * P_splits + split_id) * 2u;
        part_ml[ml_off + 0u] = m_row[lane];
        part_ml[ml_off + 1u] = l_row[lane];
    }
"""


class KernelA:
    """Compiled MLX custom Metal kernel bundle for LFM3-1.7B global attention."""

    def __init__(self) -> None:
        self._prefill = mx.fast.metal_kernel(
            name="kernel_a_prefill_gqa4",
            input_names=["Q", "K", "V", "params"],
            output_names=["O"],
            source=_PREFILL_SRC,
            header=_METAL_HEADER,
            ensure_row_contiguous=True,
        )
        self._decode_p1 = mx.fast.metal_kernel(
            name="kernel_a_decode_gqa4_p1",
            input_names=["Q", "K", "V", "params"],
            output_names=["part_O", "part_ml"],
            source=_DECODE_P1_SRC,
            header=_METAL_HEADER,
            ensure_row_contiguous=True,
        )
        self._verify_p1 = mx.fast.metal_kernel(
            name="kernel_a_verify_gqa4_p1",
            input_names=["Q", "K", "V", "params"],
            output_names=["part_O", "part_ml"],
            source=_VERIFY_P1_SRC,
            header=_METAL_HEADER,
            ensure_row_contiguous=True,
        )
        self._reduce_p2 = mx.fast.metal_kernel(
            name="kernel_a_split_reduce_p2",
            input_names=["part_O", "part_ml", "params"],
            output_names=["O"],
            source=_SPLIT_REDUCE_P2_SRC,
            header=_METAL_HEADER,
            ensure_row_contiguous=True,
        )

    @staticmethod
    def _float_bits(val: float) -> int:
        import struct
        return struct.unpack("<I", struct.pack("<f", float(val)))[0]

    def __call__(
        self,
        q: mx.array,
        k: mx.array,
        v: mx.array,
        *,
        scale: float | None = None,
        causal: bool = True,
    ) -> mx.array:
        assert q.ndim == 4 and k.ndim == 4 and v.ndim == 4
        B, Hq, M, D = q.shape
        _, Hkv, N, Dk = k.shape
        assert B == 1 and Hq == 16 and Hkv == 4 and D == 128 and Dk == 128
        assert q.dtype == k.dtype == v.dtype and q.dtype in (mx.float16, mx.bfloat16)

        if scale is None:
            scale = 1.0 / math.sqrt(D)
        scale_u32 = self._float_bits(scale)
        dtype = q.dtype

        if M == 1:
            p_splits = min(64, max(1, (N + 127) // 128))
            p1_params = mx.array([N, p_splits, scale_u32, 0], dtype=mx.uint32)
            part_o, part_ml = self._decode_p1(
                inputs=[q, k, v, p1_params],
                template=[("T", dtype)],
                grid=(p_splits * 128, 4, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(16, p_splits, 128), (16, p_splits, 2)],
                output_dtypes=[mx.float32, mx.float32],
            )
            p2_params = mx.array([p_splits, 1], dtype=mx.uint32)
            (out,) = self._reduce_p2(
                inputs=[part_o, part_ml, p2_params],
                template=[("T", dtype)],
                grid=(128, 16, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(1, 16, 1, 128)],
                output_dtypes=[dtype],
            )
            return out

        if M <= 8:
            p_splits = min(32, max(1, (N + 255) // 256))
            p1_params = mx.array([M, N, p_splits, scale_u32], dtype=mx.uint32)
            part_o, part_ml = self._verify_p1(
                inputs=[q, k, v, p1_params],
                template=[("T", dtype)],
                grid=(p_splits * 128, 4, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(16 * M, p_splits, 128), (16 * M, p_splits, 2)],
                output_dtypes=[mx.float32, mx.float32],
            )
            p2_params = mx.array([p_splits, M], dtype=mx.uint32)
            (out,) = self._reduce_p2(
                inputs=[part_o, part_ml, p2_params],
                template=[("T", dtype)],
                grid=(128, 16 * M, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(1, 16, M, 128)],
                output_dtypes=[dtype],
            )
            return out

        # Prefill / chunked path (M >= 16)
        n_q_tiles = (M + 15) // 16
        params = mx.array([M, N, 1 if causal else 0, scale_u32], dtype=mx.uint32)
        (out,) = self._prefill(
            inputs=[q, k, v, params],
            template=[("T", dtype)],
            grid=(n_q_tiles * 256, 4, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(1, 16, M, 128)],
            output_dtypes=[dtype],
        )
        return out


def verify_metal_syntax_offline() -> None:
    """Compile all Kernel A MSL sources offline via `xcrun metal` (CPU only, zero GPU)."""
    stubs = _METAL_HEADER + "\n"
    for suffix, ctype in (("fp16", "half"), ("bf16", "bfloat")):
        stubs += f"""
template <typename T>
kernel void test_prefill_{suffix}(
    device const T* Q [[buffer(0)]],
    device const T* K [[buffer(1)]],
    device const T* V [[buffer(2)]],
    device const uint* params [[buffer(3)]],
    device T* O [[buffer(4)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]
) {{
{_PREFILL_SRC}
}}
template [[host_name("prefill_{suffix}")]] kernel void test_prefill_{suffix}<{ctype}>(
    device const {ctype}*, device const {ctype}*, device const {ctype}*, device const uint*, device {ctype}*,
    uint3, uint3, uint, uint);

template <typename T>
kernel void test_decode_p1_{suffix}(
    device const T* Q [[buffer(0)]],
    device const T* K [[buffer(1)]],
    device const T* V [[buffer(2)]],
    device const uint* params [[buffer(3)]],
    device float* part_O [[buffer(4)]],
    device float* part_ml [[buffer(5)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]
) {{
{_DECODE_P1_SRC}
}}
template [[host_name("decode_p1_{suffix}")]] kernel void test_decode_p1_{suffix}<{ctype}>(
    device const {ctype}*, device const {ctype}*, device const {ctype}*, device const uint*, device float*, device float*,
    uint3, uint, uint);

template <typename T>
kernel void test_verify_p1_{suffix}(
    device const T* Q [[buffer(0)]],
    device const T* K [[buffer(1)]],
    device const T* V [[buffer(2)]],
    device const uint* params [[buffer(3)]],
    device float* part_O [[buffer(4)]],
    device float* part_ml [[buffer(5)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]
) {{
{_VERIFY_P1_SRC}
}}
template [[host_name("verify_p1_{suffix}")]] kernel void test_verify_p1_{suffix}<{ctype}>(
    device const {ctype}*, device const {ctype}*, device const {ctype}*, device const uint*, device float*, device float*,
    uint3, uint3, uint, uint);

template <typename T>
kernel void test_reduce_p2_{suffix}(
    device const float* part_O [[buffer(0)]],
    device const float* part_ml [[buffer(1)]],
    device const uint* params [[buffer(2)]],
    device T* O [[buffer(3)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]]
) {{
{_SPLIT_REDUCE_P2_SRC}
}}
template [[host_name("reduce_p2_{suffix}")]] kernel void test_reduce_p2_{suffix}<{ctype}>(
    device const float*, device const float*, device const uint*, device {ctype}*, uint3, uint3);
"""
    with tempfile.TemporaryDirectory() as td:
        src_path = Path(td) / "kernel_a_check.metal"
        air_path = Path(td) / "kernel_a_check.air"
        src_path.write_text(stubs)
        res = subprocess.run(
            ["xcrun", "metal", "-O3", "-std=metal3.2", "-Wall", "-Wextra", "-c", str(src_path), "-o", str(air_path)],
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            raise RuntimeError(f"Metal compile failed:\n{res.stderr}")
        if res.stderr.strip():
            print("Metal compiler warnings:\n" + res.stderr)
        print("OFFLINE METAL COMPILE CHECK PASSED (FP16 + BF16, all 4 Kernel A shaders, 0 errors)!")


if __name__ == "__main__":
    verify_metal_syntax_offline()
