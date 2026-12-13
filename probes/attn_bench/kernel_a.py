"""Kernel A v2: Apple9 GQA-4:1 Metal FlashAttention & Split-K Decode/Verify (BF16/FP16 + Fused Q8 KV).

Targets exact LFM3-1.7B global-attention geometry: Hq = 16, Hkv = 4 (4:1 GQA), head_dim = 128.
All kernels accept over-allocated KV caches `(1, 4, kv_stride, 128)` with explicit active length `N`
and `kv_stride` (`capacity`) and set `ensure_row_contiguous=False` so sliced caches NEVER copy 3.2 GB.

Entry points:
  - KernelA.__call__(q, k, v, n=..., kv_stride=...):
      * M == 1:      A2 (2-pass Split-K explicit 4:1 GQA FlashDecoding, vectorized 8B loads)
      * 2 <= M <= 8: A3 v2 (2-pass Split-K simdgroup_matrix GQA-4:1 verify, dual K+V SRAM tiles,
                            vectorized 128-bit uint4 loads, 2 barriers/tile instead of 4!)
      * M >= 16:     A1 v2 (dual-tile uint4 GQA-4:1 FlashAttention-2 prefill)
  - KernelA.quantize_kv_q8(x, n=..., kv_stride=...):
      * Packs (1, 4, kv_stride, 128) bf16/fp16 -> int8 (1, 4, kv_stride, 128) + fp16 scales (1, 4, kv_stride, 4)
        (group size 32 along head_dim -> 136 bytes/tok/KV-head = 1.71 GB total for 6L @ 262K).
  - KernelA.call_q8(q, k_q, k_s, v_q, v_s, n=..., kv_stride=...):
      * M == 1:      A2-Q8 (fused char4 int8 + half scale dequant in registers, 1x KV read for 4 Q-heads)
      * 2 <= M <= 8: A3-Q8 (fused 2x uint4 int8 + half scale dequant into dual K+V SRAM -> simdgroup_matrix)
"""

from __future__ import annotations

import math
import struct
import subprocess
import tempfile
from pathlib import Path

import mlx.core as mx

_METAL_HEADER = """
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant float LOG2E = 1.4426950408889634f;
"""

# ----------------------------------------------------------------------------
# Kernel A1 v2: Dual-tile uint4 GQA-4:1 FlashAttention-2 Prefill (M >= 16)
# params: uint[5] = {M, N, kv_stride, is_causal, scale_bits}
# ----------------------------------------------------------------------------
_PREFILL_SRC = """
    constexpr uint BK = 32;
    constexpr uint D = 128;
    constexpr uint KV_STRIDE = D + 8; // 136 -> multiple of 8 (16-byte aligned for uint4!)

    const uint M = params[0];
    const uint N = params[1];
    const uint kv_stride = params[2];
    const uint is_causal = params[3];
    const float scale_log2e = as_type<float>(params[4]) * LOG2E;

    const uint tg_q = threadgroup_position_in_grid.x;
    const uint kv_head = threadgroup_position_in_grid.y; // 0..3
    const uint tid = thread_position_in_threadgroup.x;   // 0..255
    const uint sg = simdgroup_index_in_threadgroup;      // 0..7
    const uint lane = thread_index_in_simdgroup;         // 0..31

    const uint q_head = kv_head * 4u + (sg & 3u);
    const uint q_row_base = tg_q * 16u + (sg >> 2u) * 8u;
    const int causal_offset = int(N) - int(M);

    // Dual K + V tiles (8.7 KB x 2) + S scratch (8.0 KB) = 25.4 KB (< 32 KB limit)
    threadgroup T k_smem[BK * KV_STRIDE];
    threadgroup T v_smem[BK * KV_STRIDE];
    threadgroup float s_smem[8 * 8 * 32];

    threadgroup float* my_s = s_smem + sg * 256u;
    threadgroup T* my_p = reinterpret_cast<threadgroup T*>(my_s);
    threadgroup float* my_diag = my_s + 128u;

    simdgroup_matrix<T, 8, 8> q_frag[16];
    if (q_row_base + 8u <= M) {
        device const T* q_ptr = Q + (ulong(q_head) * M + q_row_base) * D;
        for (uint dk = 0; dk < 16u; ++dk) {
            simdgroup_load(q_frag[dk], q_ptr + dk * 8u, D);
        }
    } else {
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

    uint max_k_tg = N;
    if (is_causal) {
        int last_q_pos = causal_offset + int(min(tg_q * 16u + 15u, M - 1u));
        max_k_tg = (last_q_pos < 0) ? 0u : min(N, uint(last_q_pos + 1));
    }

    // 256 threads load 32 x 128 T (512 uint4s): 2 uint4 loads/thread for K + 2 uint4 loads/thread for V!
    const uint load_row = tid >> 3u;         // 0..31
    const uint load_col = (tid & 7u) * 16u;  // 0, 16, ..., 112 (16-byte aligned!)
    device const T* k_head_base = K + ulong(kv_head) * kv_stride * D;
    device const T* v_head_base = V + ulong(kv_head) * kv_stride * D;

    for (uint k0 = 0; k0 < max_k_tg; k0 += BK) {
        uint k_row = k0 + load_row;
        threadgroup uint4* dk = reinterpret_cast<threadgroup uint4*>(k_smem + load_row * KV_STRIDE + load_col);
        threadgroup uint4* dv = reinterpret_cast<threadgroup uint4*>(v_smem + load_row * KV_STRIDE + load_col);
        if (k_row < N) {
            device const uint4* sk = reinterpret_cast<device const uint4*>(k_head_base + ulong(k_row) * D + load_col);
            device const uint4* sv = reinterpret_cast<device const uint4*>(v_head_base + ulong(k_row) * D + load_col);
            dk[0] = sk[0]; dk[1] = sk[1];
            dv[0] = sv[0]; dv[1] = sv[1];
        } else {
            dk[0] = uint4(0); dk[1] = uint4(0);
            dv[0] = uint4(0); dv[1] = uint4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_matrix<float, 8, 8> s_acc[4];
        for (uint c = 0; c < 4u; ++c) {
            s_acc[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        for (uint dk_i = 0; dk_i < 16u; ++dk_i) {
            for (uint c = 0; c < 4u; ++c) {
                simdgroup_matrix<T, 8, 8> k_frag;
                simdgroup_load(k_frag, k_smem + (c * 8u) * KV_STRIDE + dk_i * 8u, KV_STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s_acc[c], q_frag[dk_i], k_frag, s_acc[c]);
            }
        }
        for (uint c = 0; c < 4u; ++c) {
            simdgroup_store(s_acc[c], my_s + c * 8u, 32u);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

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
        for (uint c = 0; c < 4u; ++c) {
            for (uint d = 0; d < 16u; ++d) {
                simdgroup_matrix<T, 8, 8> v_frag;
                simdgroup_load(v_frag, v_smem + (c * 8u) * KV_STRIDE + d * 8u, KV_STRIDE);
                simdgroup_multiply_accumulate(o_acc[d], p_frag[c], v_frag, o_acc[d]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    my_diag[lane] = 0.0f;
    my_diag[lane + 32u] = 0.0f;
    if (lane < 8u) my_diag[lane * 8u + lane] = (l_row[lane] > 0.0f) ? (1.0f / l_row[lane]) : 0.0f;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_matrix<float, 8, 8> inv_l_mat;
    simdgroup_load(inv_l_mat, my_diag, 8u);
    for (uint d = 0; d < 16u; ++d) {
        simdgroup_multiply(o_acc[d], inv_l_mat, o_acc[d]);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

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
# Kernel A2 v2 Pass 1: Explicit 4:1 GQA Split-K FlashDecoding (M == 1, BF16/FP16)
# params: uint[4] = {N, kv_stride, P_splits, scale_bits}
# ----------------------------------------------------------------------------
_DECODE_P1_SRC = """
    constexpr uint D = 128;
    const uint N = params[0];
    const uint kv_stride = params[1];
    const uint P_splits = params[2];
    const float scale_log2e = as_type<float>(params[3]) * LOG2E;

    const uint split_id = threadgroup_position_in_grid.x;
    const uint kv_head = threadgroup_position_in_grid.y; // 0..3
    const uint sg = simdgroup_index_in_threadgroup;      // 0..3
    const uint lane = thread_index_in_simdgroup;         // 0..31

    const uint d0 = lane * 4u;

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

    device const T* k_base = K + ulong(kv_head) * kv_stride * D;
    device const T* v_base = V + ulong(kv_head) * kv_stride * D;

    for (uint t = t_start + sg; t < t_end; t += 4u) {
        // 8-byte vectorized load of 4 half/bfloat elements
        device const T* kt = k_base + ulong(t) * D + d0;
        float k0 = float(kt[0]), k1 = float(kt[1]), k2 = float(kt[2]), k3 = float(kt[3]);

        float s0 = simd_sum(q0[0]*k0 + q0[1]*k1 + q0[2]*k2 + q0[3]*k3);
        float s1 = simd_sum(q1[0]*k0 + q1[1]*k1 + q1[2]*k2 + q1[3]*k3);
        float s2 = simd_sum(q2[0]*k0 + q2[1]*k1 + q2[2]*k2 + q2[3]*k3);
        float s3 = simd_sum(q3[0]*k0 + q3[1]*k1 + q3[2]*k2 + q3[3]*k3);

        device const T* vt = v_base + ulong(t) * D + d0;
        float v0 = float(vt[0]), v1 = float(vt[1]), v2 = float(vt[2]), v3 = float(vt[3]);

        {
            float mn = max(m0, s0);
            float a = (m0 > -1e30f) ? exp2(m0 - mn) : 0.0f;
            float p = exp2(s0 - mn);
            l0 = l0 * a + p;
            o0[0] = o0[0]*a + p*v0; o0[1] = o0[1]*a + p*v1; o0[2] = o0[2]*a + p*v2; o0[3] = o0[3]*a + p*v3;
            m0 = mn;
        }
        {
            float mn = max(m1, s1);
            float a = (m1 > -1e30f) ? exp2(m1 - mn) : 0.0f;
            float p = exp2(s1 - mn);
            l1 = l1 * a + p;
            o1[0] = o1[0]*a + p*v0; o1[1] = o1[1]*a + p*v1; o1[2] = o1[2]*a + p*v2; o1[3] = o1[3]*a + p*v3;
            m1 = mn;
        }
        {
            float mn = max(m2, s2);
            float a = (m2 > -1e30f) ? exp2(m2 - mn) : 0.0f;
            float p = exp2(s2 - mn);
            l2 = l2 * a + p;
            o2[0] = o2[0]*a + p*v0; o2[1] = o2[1]*a + p*v1; o2[2] = o2[2]*a + p*v2; o2[3] = o2[3]*a + p*v3;
            m2 = mn;
        }
        {
            float mn = max(m3, s3);
            float a = (m3 > -1e30f) ? exp2(m3 - mn) : 0.0f;
            float p = exp2(s3 - mn);
            l3 = l3 * a + p;
            o3[0] = o3[0]*a + p*v0; o3[1] = o3[1]*a + p*v1; o3[2] = o3[2]*a + p*v2; o3[3] = o3[3]*a + p*v3;
            m3 = mn;
        }
    }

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
# Kernel A2-Q8 Pass 1: Fused 8-bit KV Explicit 4:1 GQA Split-K FlashDecoding (M == 1)
# K_q, V_q: (1, 4, kv_stride, 128) int8
# K_s, V_s: (1, 4, kv_stride, 4)   float16 (group size 32 along head_dim)
# params: uint[4] = {N, kv_stride, P_splits, scale_bits}
# ----------------------------------------------------------------------------
_DECODE_Q8_P1_SRC = """
    constexpr uint D = 128;
    const uint N = params[0];
    const uint kv_stride = params[1];
    const uint P_splits = params[2];
    const float scale_log2e = as_type<float>(params[3]) * LOG2E;

    const uint split_id = threadgroup_position_in_grid.x;
    const uint kv_head = threadgroup_position_in_grid.y; // 0..3
    const uint sg = simdgroup_index_in_threadgroup;      // 0..3
    const uint lane = thread_index_in_simdgroup;         // 0..31

    const uint d0 = lane * 4u;
    const uint grp = lane >> 3u; // 0..3: all 4 dims [d0..d0+3] sit inside ONE 32-elem quant group!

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

    device const char4* kq_base = reinterpret_cast<device const char4*>(K_q + ulong(kv_head) * kv_stride * D);
    device const char4* vq_base = reinterpret_cast<device const char4*>(V_q + ulong(kv_head) * kv_stride * D);
    device const half* ks_base = K_s + ulong(kv_head) * kv_stride * 4u;
    device const half* vs_base = V_s + ulong(kv_head) * kv_stride * 4u;

    for (uint t = t_start + sg; t < t_end; t += 4u) {
        char4 kq = kq_base[ulong(t) * 32u + lane];
        float ks = float(ks_base[ulong(t) * 4u + grp]);
        float k0 = float(kq.x) * ks;
        float k1 = float(kq.y) * ks;
        float k2 = float(kq.z) * ks;
        float k3 = float(kq.w) * ks;

        float s0 = simd_sum(q0[0]*k0 + q0[1]*k1 + q0[2]*k2 + q0[3]*k3);
        float s1 = simd_sum(q1[0]*k0 + q1[1]*k1 + q1[2]*k2 + q1[3]*k3);
        float s2 = simd_sum(q2[0]*k0 + q2[1]*k1 + q2[2]*k2 + q2[3]*k3);
        float s3 = simd_sum(q3[0]*k0 + q3[1]*k1 + q3[2]*k2 + q3[3]*k3);

        char4 vq = vq_base[ulong(t) * 32u + lane];
        float vs = float(vs_base[ulong(t) * 4u + grp]);
        float v0 = float(vq.x), v1 = float(vq.y), v2 = float(vq.z), v3 = float(vq.w);

        {
            float mn = max(m0, s0);
            float a = (m0 > -1e30f) ? exp2(m0 - mn) : 0.0f;
            float p = exp2(s0 - mn);
            float pv = p * vs;
            l0 = l0 * a + p;
            o0[0] = o0[0]*a + pv*v0; o0[1] = o0[1]*a + pv*v1; o0[2] = o0[2]*a + pv*v2; o0[3] = o0[3]*a + pv*v3;
            m0 = mn;
        }
        {
            float mn = max(m1, s1);
            float a = (m1 > -1e30f) ? exp2(m1 - mn) : 0.0f;
            float p = exp2(s1 - mn);
            float pv = p * vs;
            l1 = l1 * a + p;
            o1[0] = o1[0]*a + pv*v0; o1[1] = o1[1]*a + pv*v1; o1[2] = o1[2]*a + pv*v2; o1[3] = o1[3]*a + pv*v3;
            m1 = mn;
        }
        {
            float mn = max(m2, s2);
            float a = (m2 > -1e30f) ? exp2(m2 - mn) : 0.0f;
            float p = exp2(s2 - mn);
            float pv = p * vs;
            l2 = l2 * a + p;
            o2[0] = o2[0]*a + pv*v0; o2[1] = o2[1]*a + pv*v1; o2[2] = o2[2]*a + pv*v2; o2[3] = o2[3]*a + pv*v3;
            m2 = mn;
        }
        {
            float mn = max(m3, s3);
            float a = (m3 > -1e30f) ? exp2(m3 - mn) : 0.0f;
            float p = exp2(s3 - mn);
            float pv = p * vs;
            l3 = l3 * a + p;
            o3[0] = o3[0]*a + pv*v0; o3[1] = o3[1]*a + pv*v1; o3[2] = o3[2]*a + pv*v2; o3[3] = o3[3]*a + pv*v3;
            m3 = mn;
        }
    }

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
# Kernel A3 v2 Pass 1: Dual-tile uint4 Split-K simdgroup_matrix GQA-4:1 Verify (2 <= M <= 8)
# Fixes v1's 4 barriers + scalar loads -> dual K+V tiles (21.5 KB SRAM) + 2 barriers + uint4 loads!
# params: uint[5] = {M, N, kv_stride, P_splits, scale_bits}
# ----------------------------------------------------------------------------
_VERIFY_P1_SRC = """
    constexpr uint BK = 32;
    constexpr uint D = 128;
    constexpr uint KV_STRIDE = D + 8; // 136 -> multiple of 8 (16-byte aligned for uint4!)

    const uint M = params[0];
    const uint N = params[1];
    const uint kv_stride = params[2];
    const uint P_splits = params[3];
    const float scale_log2e = as_type<float>(params[4]) * LOG2E;

    const uint split_id = threadgroup_position_in_grid.x;
    const uint kv_head = threadgroup_position_in_grid.y; // 0..3
    const uint tid = thread_position_in_threadgroup.x;   // 0..127
    const uint sg = simdgroup_index_in_threadgroup;      // 0..3
    const uint lane = thread_index_in_simdgroup;         // 0..31

    const uint q_head = kv_head * 4u + sg;
    const int causal_offset = int(N) - int(M);

    // Single shared KV tile (8.7 KB) + S scratch (4.0 KB) = 12.7 KB -> 2 TGs/core on Apple9 (2x occupancy)!
    threadgroup T kv_smem[BK * KV_STRIDE];
    threadgroup float s_smem[4 * 8 * 32];

    threadgroup float* my_s = s_smem + sg * 256u;
    threadgroup T* my_p = reinterpret_cast<threadgroup T*>(my_s);
    threadgroup float* my_diag = my_s + 128u;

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

    const uint total_blks = (N + BK - 1u) / BK;
    const uint blks_per_split = (total_blks + P_splits - 1u) / P_splits;
    const uint k_start = split_id * blks_per_split * BK;
    const uint k_end = min(N, (split_id + 1u) * blks_per_split * BK);

    // 128 threads load 32x128 T (512 uint4s): 4 vectorized 128-bit uint4 loads per thread!
    const uint load_row = tid >> 2u;         // 0..31
    const uint load_col = (tid & 3u) * 32u;  // 0, 32, 64, 96 (16-byte aligned!)
    device const T* k_head_base = K + ulong(kv_head) * kv_stride * D;
    device const T* v_head_base = V + ulong(kv_head) * kv_stride * D;

    for (uint k0 = k_start; k0 < k_end; k0 += BK) {
        uint k_row = k0 + load_row;
        threadgroup uint4* dkv = reinterpret_cast<threadgroup uint4*>(kv_smem + load_row * KV_STRIDE + load_col);
        if (k_row < N) {
            device const uint4* sk = reinterpret_cast<device const uint4*>(k_head_base + ulong(k_row) * D + load_col);
            dkv[0] = sk[0]; dkv[1] = sk[1]; dkv[2] = sk[2]; dkv[3] = sk[3];
        } else {
            dkv[0] = uint4(0); dkv[1] = uint4(0); dkv[2] = uint4(0); dkv[3] = uint4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_matrix<float, 8, 8> s_acc[4];
        for (uint c = 0; c < 4u; ++c) {
            s_acc[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        for (uint dk_i = 0; dk_i < 16u; ++dk_i) {
            for (uint c = 0; c < 4u; ++c) {
                simdgroup_matrix<T, 8, 8> k_frag;
                simdgroup_load(k_frag, kv_smem + (c * 8u) * KV_STRIDE + dk_i * 8u, KV_STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s_acc[c], q_frag[dk_i], k_frag, s_acc[c]);
            }
        }
        for (uint c = 0; c < 4u; ++c) {
            simdgroup_store(s_acc[c], my_s + c * 8u, 32u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Start V load (4x uint4) immediately so DRAM latency overlaps with FP32 softmax!
        if (k_row < N) {
            device const uint4* sv = reinterpret_cast<device const uint4*>(v_head_base + ulong(k_row) * D + load_col);
            dkv[0] = sv[0]; dkv[1] = sv[1]; dkv[2] = sv[2]; dkv[3] = sv[3];
        } else {
            dkv[0] = uint4(0); dkv[1] = uint4(0); dkv[2] = uint4(0); dkv[3] = uint4(0);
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

# ----------------------------------------------------------------------------
# Kernel A3-Q8 Pass 1: Fused 8-bit KV Dual-tile Split-K simdgroup_matrix Verify (2 <= M <= 8)
# Each thread (load_row = tid>>2, grp = tid&3) loads ONE exact 32-elem quant group (2x uint4 = 32B)
# + ONE half scale, dequantizes on the fly into k_smem / v_smem behind a SINGLE barrier!
# params: uint[5] = {M, N, kv_stride, P_splits, scale_bits}
# ----------------------------------------------------------------------------
_VERIFY_Q8_P1_SRC = """
    constexpr uint BK = 32;
    constexpr uint D = 128;
    constexpr uint KV_STRIDE = D + 8;

    const uint M = params[0];
    const uint N = params[1];
    const uint kv_stride = params[2];
    const uint P_splits = params[3];
    const float scale_log2e = as_type<float>(params[4]) * LOG2E;

    const uint split_id = threadgroup_position_in_grid.x;
    const uint kv_head = threadgroup_position_in_grid.y; // 0..3
    const uint tid = thread_position_in_threadgroup.x;   // 0..127
    const uint sg = simdgroup_index_in_threadgroup;      // 0..3
    const uint lane = thread_index_in_simdgroup;         // 0..31

    const uint q_head = kv_head * 4u + sg;
    const int causal_offset = int(N) - int(M);

    // Single shared KV tile (8.7 KB) + S scratch (4.0 KB) = 12.7 KB -> 2 TGs/core on Apple9!
    threadgroup T kv_smem[BK * KV_STRIDE];
    threadgroup float s_smem[4 * 8 * 32];

    threadgroup float* my_s = s_smem + sg * 256u;
    threadgroup T* my_p = reinterpret_cast<threadgroup T*>(my_s);
    threadgroup float* my_diag = my_s + 128u;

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

    const uint total_blks = (N + BK - 1u) / BK;
    const uint blks_per_split = (total_blks + P_splits - 1u) / P_splits;
    const uint k_start = split_id * blks_per_split * BK;
    const uint k_end = min(N, (split_id + 1u) * blks_per_split * BK);

    // 128 threads: load_row (0..31), grp (0..3) = exact 32-elem quant group [grp*32 .. grp*32+31]!
    const uint load_row = tid >> 2u;
    const uint grp = tid & 3u;
    const uint load_col = grp * 32u;

    device const char4* kq_base = reinterpret_cast<device const char4*>(K_q + ulong(kv_head) * kv_stride * D);
    device const char4* vq_base = reinterpret_cast<device const char4*>(V_q + ulong(kv_head) * kv_stride * D);
    device const half* ks_base = K_s + ulong(kv_head) * kv_stride * 4u;
    device const half* vs_base = V_s + ulong(kv_head) * kv_stride * 4u;

    for (uint k0 = k_start; k0 < k_end; k0 += BK) {
        uint k_row = k0 + load_row;
        threadgroup T* dkv = kv_smem + load_row * KV_STRIDE + load_col;
        if (k_row < N) {
            half ks = ks_base[ulong(k_row) * 4u + grp];
            device const char4* sk = kq_base + ulong(k_row) * 32u + grp * 8u;
            for (uint i = 0; i < 8u; ++i) {
                char4 kb = sk[i];
                uint o = i * 4u;
                dkv[o + 0u] = T(half(kb.x) * ks);
                dkv[o + 1u] = T(half(kb.y) * ks);
                dkv[o + 2u] = T(half(kb.z) * ks);
                dkv[o + 3u] = T(half(kb.w) * ks);
            }
        } else {
            threadgroup uint4* dkv4 = reinterpret_cast<threadgroup uint4*>(dkv);
            dkv4[0] = uint4(0); dkv4[1] = uint4(0); dkv4[2] = uint4(0); dkv4[3] = uint4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_matrix<float, 8, 8> s_acc[4];
        for (uint c = 0; c < 4u; ++c) {
            s_acc[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        for (uint dk_i = 0; dk_i < 16u; ++dk_i) {
            for (uint c = 0; c < 4u; ++c) {
                simdgroup_matrix<T, 8, 8> k_frag;
                simdgroup_load(k_frag, kv_smem + (c * 8u) * KV_STRIDE + dk_i * 8u, KV_STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s_acc[c], q_frag[dk_i], k_frag, s_acc[c]);
            }
        }
        for (uint c = 0; c < 4u; ++c) {
            simdgroup_store(s_acc[c], my_s + c * 8u, 32u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Dequant V into kv_smem while overlapping with softmax
        if (k_row < N) {
            half vs = vs_base[ulong(k_row) * 4u + grp];
            device const char4* sv = vq_base + ulong(k_row) * 32u + grp * 8u;
            for (uint i = 0; i < 8u; ++i) {
                char4 vb = sv[i];
                uint o = i * 4u;
                dkv[o + 0u] = T(half(vb.x) * vs);
                dkv[o + 1u] = T(half(vb.y) * vs);
                dkv[o + 2u] = T(half(vb.z) * vs);
                dkv[o + 3u] = T(half(vb.w) * vs);
            }
        } else {
            threadgroup uint4* dkv4 = reinterpret_cast<threadgroup uint4*>(dkv);
            dkv4[0] = uint4(0); dkv4[1] = uint4(0); dkv4[2] = uint4(0); dkv4[3] = uint4(0);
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

# ----------------------------------------------------------------------------
# Shared Pass 2 Split-K Reduction (for A2, A2-Q8, A3, A3-Q8)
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
# Fast Group-32 Symmetric Q8 KV Quantizer Kernel
# Inputs:  X (1, 4, kv_stride, 128) T, params (uint2: N, kv_stride)
# Outputs: X_q (1, 4, kv_stride, 128) int8, X_s (1, 4, kv_stride, 4) float16
# Grid:    (N * 128, 4, 1), Threadgroup: (128, 1, 1) -> 4 simdgroups = 4 groups of 32!
# ----------------------------------------------------------------------------
_QUANTIZE_Q8_SRC = """
    constexpr uint D = 128;
    const uint kv_stride = params[1];
    const uint tok = threadgroup_position_in_grid.x;
    const uint kv_head = threadgroup_position_in_grid.y;
    const uint grp = simdgroup_index_in_threadgroup; // 0..3 (exact 32-elem group!)
    const uint lane = thread_index_in_simdgroup;     // 0..31

    const ulong base = (ulong(kv_head) * kv_stride + tok) * D + grp * 32u + lane;
    float v = float(X[base]);
    float amax = simd_max(abs(v));
    float scale = (amax > 1e-8f) ? (amax / 127.0f) : 1e-8f;
    float inv_scale = 1.0f / scale;
    int q = clamp(int(rint(v * inv_scale)), -127, 127);
    X_q[base] = char(q);
    if (lane == 0u) {
        X_s[(ulong(kv_head) * kv_stride + tok) * 4u + grp] = half(scale);
    }
"""


class KernelA:
    """Compiled MLX custom Metal kernel bundle for LFM3-1.7B global attention (v2)."""

    def __init__(self) -> None:
        self._prefill = mx.fast.metal_kernel(
            name="kernel_a_prefill_gqa4_v2",
            input_names=["Q", "K", "V", "params"],
            output_names=["O"],
            source=_PREFILL_SRC,
            header=_METAL_HEADER,
            ensure_row_contiguous=False,
        )
        self._decode_p1 = mx.fast.metal_kernel(
            name="kernel_a_decode_gqa4_v2_p1",
            input_names=["Q", "K", "V", "params"],
            output_names=["part_O", "part_ml"],
            source=_DECODE_P1_SRC,
            header=_METAL_HEADER,
            ensure_row_contiguous=False,
        )
        self._decode_q8_p1 = mx.fast.metal_kernel(
            name="kernel_a_decode_gqa4_q8_p1",
            input_names=["Q", "K_q", "K_s", "V_q", "V_s", "params"],
            output_names=["part_O", "part_ml"],
            source=_DECODE_Q8_P1_SRC,
            header=_METAL_HEADER,
            ensure_row_contiguous=False,
        )
        self._verify_p1 = mx.fast.metal_kernel(
            name="kernel_a_verify_gqa4_v2_p1",
            input_names=["Q", "K", "V", "params"],
            output_names=["part_O", "part_ml"],
            source=_VERIFY_P1_SRC,
            header=_METAL_HEADER,
            ensure_row_contiguous=False,
        )
        self._verify_q8_p1 = mx.fast.metal_kernel(
            name="kernel_a_verify_gqa4_q8_p1",
            input_names=["Q", "K_q", "K_s", "V_q", "V_s", "params"],
            output_names=["part_O", "part_ml"],
            source=_VERIFY_Q8_P1_SRC,
            header=_METAL_HEADER,
            ensure_row_contiguous=False,
        )
        self._reduce_p2 = mx.fast.metal_kernel(
            name="kernel_a_split_reduce_p2",
            input_names=["part_O", "part_ml", "params"],
            output_names=["O"],
            source=_SPLIT_REDUCE_P2_SRC,
            header=_METAL_HEADER,
            ensure_row_contiguous=True,
        )
        self._quantize_q8 = mx.fast.metal_kernel(
            name="kernel_a_quantize_kv_q8",
            input_names=["X", "params"],
            output_names=["X_q", "X_s"],
            source=_QUANTIZE_Q8_SRC,
            header=_METAL_HEADER,
            ensure_row_contiguous=False,
        )

    @staticmethod
    def _float_bits(val: float) -> int:
        return struct.unpack("<I", struct.pack("<f", float(val)))[0]

    def quantize_kv_q8(self, x: mx.array, *, n: int | None = None, kv_stride: int | None = None) -> tuple[mx.array, mx.array]:
        """Quantize (1, 4, kv_stride, 128) bf16/fp16 cache -> (int8, float16 scales) for active tokens [0..n)."""
        assert x.ndim == 4 and x.shape[0] == 1 and x.shape[1] == 4 and x.shape[3] == 128
        stride = int(kv_stride if kv_stride is not None else x.shape[2])
        active_n = int(n if n is not None else x.shape[2])
        params = mx.array([active_n, stride], dtype=mx.uint32)
        xq, xs = self._quantize_q8(
            inputs=[x, params],
            template=[("T", x.dtype)],
            grid=(active_n * 128, 4, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(1, 4, stride, 128), (1, 4, stride, 4)],
            output_dtypes=[mx.int8, mx.float16],
        )
        return xq, xs

    def __call__(
        self,
        q: mx.array,
        k: mx.array,
        v: mx.array,
        *,
        scale: float | None = None,
        causal: bool = True,
        n: int | None = None,
        kv_stride: int | None = None,
        p_splits: int | None = None,
    ) -> mx.array:
        assert q.ndim == 4 and k.ndim == 4 and v.ndim == 4
        B, Hq, M, D = q.shape
        _, Hkv, cap_k, Dk = k.shape
        assert B == 1 and Hq == 16 and Hkv == 4 and D == 128 and Dk == 128
        assert q.dtype == k.dtype == v.dtype and q.dtype in (mx.float16, mx.bfloat16)
        q = mx.contiguous(q)

        active_n = int(n if n is not None else cap_k)
        stride = int(kv_stride if kv_stride is not None else cap_k)
        if scale is None:
            scale = 1.0 / math.sqrt(D)
        scale_u32 = self._float_bits(scale)
        dtype = q.dtype

        if M == 1:
            splits = p_splits if p_splits is not None else min(64, max(1, (active_n + 127) // 128))
            p1_params = mx.array([active_n, stride, splits, scale_u32], dtype=mx.uint32)
            part_o, part_ml = self._decode_p1(
                inputs=[q, k, v, p1_params],
                template=[("T", dtype)],
                grid=(splits * 128, 4, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(16, splits, 128), (16, splits, 2)],
                output_dtypes=[mx.float32, mx.float32],
            )
            p2_params = mx.array([splits, 1], dtype=mx.uint32)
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
            splits = p_splits if p_splits is not None else (64 if active_n >= 65536 else min(32, max(1, (active_n + 255) // 256)))
            p1_params = mx.array([M, active_n, stride, splits, scale_u32], dtype=mx.uint32)
            part_o, part_ml = self._verify_p1(
                inputs=[q, k, v, p1_params],
                template=[("T", dtype)],
                grid=(splits * 128, 4, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(16 * M, splits, 128), (16 * M, splits, 2)],
                output_dtypes=[mx.float32, mx.float32],
            )
            p2_params = mx.array([splits, M], dtype=mx.uint32)
            (out,) = self._reduce_p2(
                inputs=[part_o, part_ml, p2_params],
                template=[("T", dtype)],
                grid=(128, 16 * M, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(1, 16, M, 128)],
                output_dtypes=[dtype],
            )
            return out

        n_q_tiles = (M + 15) // 16
        params = mx.array([M, active_n, stride, 1 if causal else 0, scale_u32], dtype=mx.uint32)
        (out,) = self._prefill(
            inputs=[q, k, v, params],
            template=[("T", dtype)],
            grid=(n_q_tiles * 256, 4, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(1, 16, M, 128)],
            output_dtypes=[dtype],
        )
        return out

    def call_q8(
        self,
        q: mx.array,
        k_q: mx.array,
        k_s: mx.array,
        v_q: mx.array,
        v_s: mx.array,
        *,
        scale: float | None = None,
        n: int | None = None,
        kv_stride: int | None = None,
        p_splits: int | None = None,
    ) -> mx.array:
        """Fused 8-bit KV decode (M==1) and speculative verify (2<=M<=8) with zero-copy capacity stride."""
        B, Hq, M, D = q.shape
        assert B == 1 and Hq == 16 and D == 128 and 1 <= M <= 8
        assert k_q.dtype == mx.int8 and v_q.dtype == mx.int8
        assert k_s.dtype == mx.float16 and v_s.dtype == mx.float16
        q = mx.contiguous(q)
        active_n = int(n if n is not None else k_q.shape[2])
        stride = int(kv_stride if kv_stride is not None else k_q.shape[2])
        if scale is None:
            scale = 1.0 / math.sqrt(D)
        scale_u32 = self._float_bits(scale)
        dtype = q.dtype

        if M == 1:
            splits = p_splits if p_splits is not None else min(64, max(1, (active_n + 127) // 128))
            p1_params = mx.array([active_n, stride, splits, scale_u32], dtype=mx.uint32)
            part_o, part_ml = self._decode_q8_p1(
                inputs=[q, k_q, k_s, v_q, v_s, p1_params],
                template=[("T", dtype)],
                grid=(splits * 128, 4, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(16, splits, 128), (16, splits, 2)],
                output_dtypes=[mx.float32, mx.float32],
            )
            p2_params = mx.array([splits, 1], dtype=mx.uint32)
            (out,) = self._reduce_p2(
                inputs=[part_o, part_ml, p2_params],
                template=[("T", dtype)],
                grid=(128, 16, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(1, 16, 1, 128)],
                output_dtypes=[dtype],
            )
            return out

        splits = p_splits if p_splits is not None else (64 if active_n >= 65536 else min(32, max(1, (active_n + 255) // 256)))
        p1_params = mx.array([M, active_n, stride, splits, scale_u32], dtype=mx.uint32)
        part_o, part_ml = self._verify_q8_p1(
            inputs=[q, k_q, k_s, v_q, v_s, p1_params],
            template=[("T", dtype)],
            grid=(splits * 128, 4, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(16 * M, splits, 128), (16 * M, splits, 2)],
            output_dtypes=[mx.float32, mx.float32],
        )
        p2_params = mx.array([splits, M], dtype=mx.uint32)
        (out,) = self._reduce_p2(
            inputs=[part_o, part_ml, p2_params],
            template=[("T", dtype)],
            grid=(128, 16 * M, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(1, 16, M, 128)],
            output_dtypes=[dtype],
        )
        return out


def verify_metal_syntax_offline() -> None:
    """Compile all 7 Kernel A v2 MSL shaders offline via `xcrun metal` (CPU only, zero GPU)."""
    stubs = _METAL_HEADER + "\n"
    for suffix, ctype in (("fp16", "half"), ("bf16", "bfloat")):
        stubs += f"""
template <typename T>
kernel void test_prefill_{suffix}(
    device const T* Q [[buffer(0)]], device const T* K [[buffer(1)]], device const T* V [[buffer(2)]],
    device const uint* params [[buffer(3)]], device T* O [[buffer(4)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]
) {{ {_PREFILL_SRC} }}
template [[host_name("prefill_{suffix}")]] kernel void test_prefill_{suffix}<{ctype}>(
    device const {ctype}*, device const {ctype}*, device const {ctype}*, device const uint*, device {ctype}*,
    uint3, uint3, uint, uint);

template <typename T>
kernel void test_decode_p1_{suffix}(
    device const T* Q [[buffer(0)]], device const T* K [[buffer(1)]], device const T* V [[buffer(2)]],
    device const uint* params [[buffer(3)]], device float* part_O [[buffer(4)]], device float* part_ml [[buffer(5)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]
) {{ {_DECODE_P1_SRC} }}
template [[host_name("decode_p1_{suffix}")]] kernel void test_decode_p1_{suffix}<{ctype}>(
    device const {ctype}*, device const {ctype}*, device const {ctype}*, device const uint*, device float*, device float*,
    uint3, uint, uint);

template <typename T>
kernel void test_decode_q8_p1_{suffix}(
    device const T* Q [[buffer(0)]], device const char* K_q [[buffer(1)]], device const half* K_s [[buffer(2)]],
    device const char* V_q [[buffer(3)]], device const half* V_s [[buffer(4)]], device const uint* params [[buffer(5)]],
    device float* part_O [[buffer(6)]], device float* part_ml [[buffer(7)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]
) {{ {_DECODE_Q8_P1_SRC} }}
template [[host_name("decode_q8_p1_{suffix}")]] kernel void test_decode_q8_p1_{suffix}<{ctype}>(
    device const {ctype}*, device const char*, device const half*, device const char*, device const half*,
    device const uint*, device float*, device float*, uint3, uint, uint);

template <typename T>
kernel void test_verify_p1_{suffix}(
    device const T* Q [[buffer(0)]], device const T* K [[buffer(1)]], device const T* V [[buffer(2)]],
    device const uint* params [[buffer(3)]], device float* part_O [[buffer(4)]], device float* part_ml [[buffer(5)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]
) {{ {_VERIFY_P1_SRC} }}
template [[host_name("verify_p1_{suffix}")]] kernel void test_verify_p1_{suffix}<{ctype}>(
    device const {ctype}*, device const {ctype}*, device const {ctype}*, device const uint*, device float*, device float*,
    uint3, uint3, uint, uint);

template <typename T>
kernel void test_verify_q8_p1_{suffix}(
    device const T* Q [[buffer(0)]], device const char* K_q [[buffer(1)]], device const half* K_s [[buffer(2)]],
    device const char* V_q [[buffer(3)]], device const half* V_s [[buffer(4)]], device const uint* params [[buffer(5)]],
    device float* part_O [[buffer(6)]], device float* part_ml [[buffer(7)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]
) {{ {_VERIFY_Q8_P1_SRC} }}
template [[host_name("verify_q8_p1_{suffix}")]] kernel void test_verify_q8_p1_{suffix}<{ctype}>(
    device const {ctype}*, device const char*, device const half*, device const char*, device const half*,
    device const uint*, device float*, device float*, uint3, uint3, uint, uint);

template <typename T>
kernel void test_reduce_p2_{suffix}(
    device const float* part_O [[buffer(0)]], device const float* part_ml [[buffer(1)]],
    device const uint* params [[buffer(2)]], device T* O [[buffer(3)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]]
) {{ {_SPLIT_REDUCE_P2_SRC} }}
template [[host_name("reduce_p2_{suffix}")]] kernel void test_reduce_p2_{suffix}<{ctype}>(
    device const float*, device const float*, device const uint*, device {ctype}*, uint3, uint3);

template <typename T>
kernel void test_quant_q8_{suffix}(
    device const T* X [[buffer(0)]], device const uint* params [[buffer(1)]],
    device char* X_q [[buffer(2)]], device half* X_s [[buffer(3)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]
) {{ {_QUANTIZE_Q8_SRC} }}
template [[host_name("quant_q8_{suffix}")]] kernel void test_quant_q8_{suffix}<{ctype}>(
    device const {ctype}*, device const uint*, device char*, device half*, uint3, uint, uint);
"""
    with tempfile.TemporaryDirectory() as td:
        src_path = Path(td) / "kernel_a_v2_check.metal"
        air_path = Path(td) / "kernel_a_v2_check.air"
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
        print("OFFLINE METAL COMPILE CHECK PASSED (FP16 + BF16, all 7 Kernel A v2 shaders, 0 errors)!")


if __name__ == "__main__":
    verify_metal_syntax_offline()
