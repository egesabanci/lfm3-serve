"""Production Apple9 GQA-4:1 Metal attention kernels for LFM3-1.7B (FP16/BF16 + Fused Q8 KV).

All KV-reading kernels accept fixed-capacity `(1, 4, kv_stride, 128)` backing buffers with explicit
active length `N` and `kv_stride` (`capacity`) and set `ensure_row_contiguous=False` so sliced caches
never trigger a 3.2 GB copy.

Includes:
  - A1-Q8 (`M > 8`):    64 Q-rows/TG (4 Q-heads x 16 queries), 8 SGs, 16 KB TG SRAM, direct Q8 KV prefill (2.87 TF alone / 2.86 TF under DRAM load)
  - A2 (`M == 1`):      Explicit 4:1 GQA 2-pass Split-K FlashDecoding (FP16/BF16 and Fused Q8 KV)
  - A3 (`2 <= M <= 8`): 12.7 KB 2x-occupancy Split-K simdgroup_matrix GQA-4:1 verify (FP16/BF16 and Fused Q8 KV)
  - Q8 KV helpers:      `quantize_chunk_q8` (packs L new tokens in <0.15ms) and `dequant_kv_q8` (Steel fallback)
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
# A2 Pass 1 (16-bit KV): Explicit 4:1 GQA Split-K FlashDecoding (M == 1)
# params: uint[4] = {N, kv_stride, P_splits, scale_bits}
# ----------------------------------------------------------------------------
_DECODE_16B_P1_SRC = """
    constexpr uint D = 128;
    const uint N = params[0];
    const uint kv_stride = params[1];
    const uint P_splits = params[2];
    const float scale_log2e = as_type<float>(params[3]) * LOG2E;

    const uint split_id = threadgroup_position_in_grid.x;
    const uint kv_head = threadgroup_position_in_grid.y;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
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
        for (uint s = 0; s < 4u; ++s) acc += sm_o[((s * 4u + h) * 128u) + d0 + i] * w[s];
        part_O[out_o_off + i] = acc;
    }
    if (lane == 0u) {
        ulong ml_off = ((ulong(kv_head) * 4u + h) * P_splits + split_id) * 2u;
        part_ml[ml_off + 0u] = mg;
        part_ml[ml_off + 1u] = lg;
    }
"""

# ----------------------------------------------------------------------------
# A2-Q8 Pass 1: Fused 8-bit KV Explicit 4:1 GQA Split-K FlashDecoding (M == 1)
# ----------------------------------------------------------------------------
_DECODE_Q8_P1_SRC = """
    constexpr uint D = 128;
    const uint N = params[0];
    const uint kv_stride = params[1];
    const uint P_splits = params[2];
    const float scale_log2e = as_type<float>(params[3]) * LOG2E;

    const uint split_id = threadgroup_position_in_grid.x;
    const uint kv_head = threadgroup_position_in_grid.y;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint d0 = lane * 4u;
    const uint grp = lane >> 3u;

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
        float k0 = float(kq.x) * ks, k1 = float(kq.y) * ks, k2 = float(kq.z) * ks, k3 = float(kq.w) * ks;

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
        for (uint s = 0; s < 4u; ++s) acc += sm_o[((s * 4u + h) * 128u) + d0 + i] * w[s];
        part_O[out_o_off + i] = acc;
    }
    if (lane == 0u) {
        ulong ml_off = ((ulong(kv_head) * 4u + h) * P_splits + split_id) * 2u;
        part_ml[ml_off + 0u] = mg;
        part_ml[ml_off + 1u] = lg;
    }
"""

# ----------------------------------------------------------------------------
# A3 Pass 1 (16-bit KV): 12.7 KB 2x-occupancy uint4 Split-K simdgroup_matrix Verify (2 <= M <= 8)
# ----------------------------------------------------------------------------
_VERIFY_16B_P1_SRC = """
    constexpr uint BK = 32;
    constexpr uint D = 128;
    constexpr uint KV_STRIDE = D + 8;

    const uint M = params[0];
    const uint N = params[1];
    const uint kv_stride = params[2];
    const uint P_splits = params[3];
    const float scale_log2e = as_type<float>(params[4]) * LOG2E;

    const uint split_id = threadgroup_position_in_grid.x;
    const uint kv_head = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    const uint q_head = kv_head * 4u + sg;
    const int causal_offset = int(N) - int(M);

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
    for (uint d = 0; d < 16u; ++d) o_acc[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    float m_row[8], l_row[8];
    for (uint r = 0; r < 8u; ++r) { m_row[r] = -INFINITY; l_row[r] = 0.0f; }

    const uint total_blks = (N + BK - 1u) / BK;
    const uint blks_per_split = (total_blks + P_splits - 1u) / P_splits;
    const uint k_start = split_id * blks_per_split * BK;
    const uint k_end = min(N, (split_id + 1u) * blks_per_split * BK);

    const uint load_row = tid >> 2u;
    const uint load_col = (tid & 3u) * 32u;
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
        for (uint c = 0; c < 4u; ++c) s_acc[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint dk_i = 0; dk_i < 16u; ++dk_i) {
            for (uint c = 0; c < 4u; ++c) {
                simdgroup_matrix<T, 8, 8> k_frag;
                simdgroup_load(k_frag, kv_smem + (c * 8u) * KV_STRIDE + dk_i * 8u, KV_STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s_acc[c], q_frag[dk_i], k_frag, s_acc[c]);
            }
        }
        for (uint c = 0; c < 4u; ++c) simdgroup_store(s_acc[c], my_s + c * 8u, 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (k_row < N) {
            device const uint4* sv = reinterpret_cast<device const uint4*>(v_head_base + ulong(k_row) * D + load_col);
            dkv[0] = sv[0]; dkv[1] = sv[1]; dkv[2] = sv[2]; dkv[3] = sv[3];
        } else {
            dkv[0] = uint4(0); dkv[1] = uint4(0); dkv[2] = uint4(0); dkv[3] = uint4(0);
        }

        const uint k_pos = k0 + lane;
        float p_reg[8], alpha_row[8];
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
            if (m_old > -1e30f && m_new > m_old) { alpha = exp2(m_old - m_new); any_rescaled = true; }
            alpha_row[r] = alpha;
            l_row[r] = l_row[r] * alpha + l_blk;
            m_row[r] = m_new;
            p_reg[r] = p_val;
        }
        for (uint r = 0; r < 8u; ++r) my_p[r * 32u + lane] = T(p_reg[r]);
        if (any_rescaled) {
            my_diag[lane] = 0.0f; my_diag[lane + 32u] = 0.0f;
            if (lane < 8u) my_diag[lane * 8u + lane] = alpha_row[lane];
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_matrix<float, 8, 8> alpha_mat;
            simdgroup_load(alpha_mat, my_diag, 8u);
            for (uint d = 0; d < 16u; ++d) simdgroup_multiply(o_acc[d], alpha_mat, o_acc[d]);
        } else {
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_matrix<T, 8, 8> p_frag[4];
        for (uint c = 0; c < 4u; ++c) simdgroup_load(p_frag[c], my_p + c * 8u, 32u);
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
        for (uint sub = 0; sub < 4u; ++sub) simdgroup_store(o_acc[seg * 4u + sub], my_s + sub * 8u, 32u);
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
# A3-Q8 Pass 1: Fused 8-bit KV 12.7 KB Split-K simdgroup_matrix Verify (2 <= M <= 8)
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
    const uint kv_head = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    const uint q_head = kv_head * 4u + sg;
    const int causal_offset = int(N) - int(M);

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
        for (uint sub = 0; sub < 4u; ++sub) simdgroup_load(q_frag[seg * 4u + sub], my_p + sub * 8u, 32u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_matrix<float, 8, 8> o_acc[16];
    for (uint d = 0; d < 16u; ++d) o_acc[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    float m_row[8], l_row[8];
    for (uint r = 0; r < 8u; ++r) { m_row[r] = -INFINITY; l_row[r] = 0.0f; }

    const uint total_blks = (N + BK - 1u) / BK;
    const uint blks_per_split = (total_blks + P_splits - 1u) / P_splits;
    const uint k_start = split_id * blks_per_split * BK;
    const uint k_end = min(N, (split_id + 1u) * blks_per_split * BK);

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
                dkv[o + 0u] = T(half(kb.x) * ks); dkv[o + 1u] = T(half(kb.y) * ks);
                dkv[o + 2u] = T(half(kb.z) * ks); dkv[o + 3u] = T(half(kb.w) * ks);
            }
        } else {
            threadgroup uint4* dkv4 = reinterpret_cast<threadgroup uint4*>(dkv);
            dkv4[0] = uint4(0); dkv4[1] = uint4(0); dkv4[2] = uint4(0); dkv4[3] = uint4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_matrix<float, 8, 8> s_acc[4];
        for (uint c = 0; c < 4u; ++c) s_acc[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint dk_i = 0; dk_i < 16u; ++dk_i) {
            for (uint c = 0; c < 4u; ++c) {
                simdgroup_matrix<T, 8, 8> k_frag;
                simdgroup_load(k_frag, kv_smem + (c * 8u) * KV_STRIDE + dk_i * 8u, KV_STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s_acc[c], q_frag[dk_i], k_frag, s_acc[c]);
            }
        }
        for (uint c = 0; c < 4u; ++c) simdgroup_store(s_acc[c], my_s + c * 8u, 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (k_row < N) {
            half vs = vs_base[ulong(k_row) * 4u + grp];
            device const char4* sv = vq_base + ulong(k_row) * 32u + grp * 8u;
            for (uint i = 0; i < 8u; ++i) {
                char4 vb = sv[i];
                uint o = i * 4u;
                dkv[o + 0u] = T(half(vb.x) * vs); dkv[o + 1u] = T(half(vb.y) * vs);
                dkv[o + 2u] = T(half(vb.z) * vs); dkv[o + 3u] = T(half(vb.w) * vs);
            }
        } else {
            threadgroup uint4* dkv4 = reinterpret_cast<threadgroup uint4*>(dkv);
            dkv4[0] = uint4(0); dkv4[1] = uint4(0); dkv4[2] = uint4(0); dkv4[3] = uint4(0);
        }

        const uint k_pos = k0 + lane;
        float p_reg[8], alpha_row[8];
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
            if (m_old > -1e30f && m_new > m_old) { alpha = exp2(m_old - m_new); any_rescaled = true; }
            alpha_row[r] = alpha;
            l_row[r] = l_row[r] * alpha + l_blk;
            m_row[r] = m_new;
            p_reg[r] = p_val;
        }
        for (uint r = 0; r < 8u; ++r) my_p[r * 32u + lane] = T(p_reg[r]);
        if (any_rescaled) {
            my_diag[lane] = 0.0f; my_diag[lane + 32u] = 0.0f;
            if (lane < 8u) my_diag[lane * 8u + lane] = alpha_row[lane];
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_matrix<float, 8, 8> alpha_mat;
            simdgroup_load(alpha_mat, my_diag, 8u);
            for (uint d = 0; d < 16u; ++d) simdgroup_multiply(o_acc[d], alpha_mat, o_acc[d]);
        } else {
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_matrix<T, 8, 8> p_frag[4];
        for (uint c = 0; c < 4u; ++c) simdgroup_load(p_frag[c], my_p + c * 8u, 32u);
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
        for (uint sub = 0; sub < 4u; ++sub) simdgroup_store(o_acc[seg * 4u + sub], my_s + sub * 8u, 32u);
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
# Shared Pass 2 Split-K Reduction
# ----------------------------------------------------------------------------
_SPLIT_REDUCE_P2_SRC = """
    constexpr uint D = 128;
    const uint P_splits = params[0];
    const uint row_id = threadgroup_position_in_grid.y;
    const uint d = thread_position_in_threadgroup.x;

    device const float* ml_row = part_ml + ulong(row_id) * P_splits * 2u;
    device const float* o_row = part_O + ulong(row_id) * P_splits * D;

    float m_max = -INFINITY;
    for (uint s = 0; s < P_splits; ++s) m_max = max(m_max, ml_row[s * 2u]);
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
# Fast Group-32 Symmetric Q8 Quantize (for L new tokens) & Dequant (for M > 8 Steel prefill)
# ----------------------------------------------------------------------------
_QUANTIZE_CHUNK_Q8_SRC = """
    constexpr uint D = 128;
    const uint L = params[0];
    const uint tok = threadgroup_position_in_grid.x;
    const uint kv_head = threadgroup_position_in_grid.y;
    const uint grp = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    const ulong base = (ulong(kv_head) * L + tok) * D + grp * 32u + lane;
    float v = float(X[base]);
    float amax = simd_max(abs(v));
    float scale = (amax > 1e-8f) ? (amax / 127.0f) : 1e-8f;
    int q = clamp(int(rint(v / scale)), -127, 127);
    X_q[base] = char(q);
    if (lane == 0u) X_s[(ulong(kv_head) * L + tok) * 4u + grp] = half(scale);
"""

_DEQUANT_KV_Q8_SRC = """
    constexpr uint D = 128;
    const uint N = params[0];
    const uint kv_stride = params[1];
    const uint tok = threadgroup_position_in_grid.x;
    const uint kv_head = threadgroup_position_in_grid.y;
    const uint grp = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    const ulong src_off = (ulong(kv_head) * kv_stride + tok) * D + grp * 32u + lane;
    const ulong dst_off = (ulong(kv_head) * N + tok) * D + grp * 32u + lane;
    half sc = X_s[(ulong(kv_head) * kv_stride + tok) * 4u + grp];
    Out[dst_off] = T(half(X_q[src_off]) * sc);
"""


# ----------------------------------------------------------------------------
# A1-Q8 Prefill (M > 8): Apple9 GQA-4:1 Shared-KV Direct-Q8 FlashAttention (Try #4 winner: 4a_vt4_latepref)
#   - 1 TG = 1 KV head x all 4 Q heads x BQ=16 queries = 64 Q-rows, 8 SGs (256 threads), exact 16 KB TG SRAM (2 TGs/core)
#   - Pre-transposed K_sh[128][32] (8 KB) + V_sh[32][128] (8 KB); 100% in-register softmax via simdgroup_matrix::thread_elements()
#   - Late uint4 prefetch after softmax overlaps DRAM loads with all 64 P x V MMAs; 120.5 FLOPs/byte (3.8x MLX Steel)
# params: uint[6] = {M, N, kv_stride, q_offset, causal, scale_bits}
# ----------------------------------------------------------------------------
_PREFILL_Q8_A1_SRC = """
    constexpr uint D = 128u;
    constexpr uint KS = 128u;
    const uint M = params[0];
    const uint N = params[1];
    const uint kv_stride = params[2];
    const uint q_offset = params[3];
    const uint causal = params[4];
    const float scale_log2e = as_type<float>(params[5]) * LOG2E;
    const half scale_h = half(scale_log2e);

    const uint q_tile = threadgroup_position_in_grid.x;
    const uint kv_head = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    const uint g = sg >> 1u;
    const uint sub = sg & 1u;
    const uint q_head = kv_head * 4u + g;
    const uint q_row_base = q_tile * 16u + sub * 8u;

    // Verified Apple9 M3 simdgroup_matrix<float/half, 8, 8> hardware lane layout (4-lane row XOR = 1, 8)
    const uint row_in_8 = ((lane >> 1u) & 3u) | ((lane >> 2u) & 4u);
    const uint col0_in_8 = ((lane & 1u) << 1u) | ((lane >> 1u) & 4u);
    const int my_lim = causal ? min(int(N), int(q_offset + q_row_base + row_in_8) + 1) : int(N);

    threadgroup half K_sh[128u * 32u];
    threadgroup half V_sh[32u * 128u];

    simdgroup_matrix<half, 8, 8> Q_reg[16];
    device const half* q_ptr = Q + ulong(q_head) * M * D;
    if (q_tile * 16u + 16u <= M) {
        #pragma clang loop unroll(full)
        for (uint d = 0; d < 16u; ++d) {
            simdgroup_load(Q_reg[d], q_ptr + ulong(q_row_base) * D + d * 8u, D);
            Q_reg[d].thread_elements()[0] *= scale_h;
            Q_reg[d].thread_elements()[1] *= scale_h;
        }
    } else {
        for (uint phase = 0; phase < 2u; ++phase) {
            if ((sg >> 2u) == phase) {
                uint lsg = sg & 3u;
                for (uint r = 0; r < 8u; ++r) {
                    uint gr = min(q_row_base + r, M - 1u);
                    for (uint c = lane; c < D; c += 32u) {
                        V_sh[(lsg * 8u + r) * KS + c] = half(float(q_ptr[ulong(gr) * D + c]) * scale_log2e);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if ((sg >> 2u) == phase) {
                uint lsg = sg & 3u;
                #pragma clang loop unroll(full)
                for (uint d = 0; d < 16u; ++d) simdgroup_load(Q_reg[d], V_sh + (lsg * 8u) * KS + d * 8u, KS);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    simdgroup_matrix<float, 8, 8> O_acc[16];
    #pragma clang loop unroll(full)
    for (uint d = 0; d < 16u; ++d) O_acc[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    float m_row = -INFINITY;
    float l_row = 0.0f;

    const uint tile_max_q = min(q_tile * 16u + 15u, M - 1u);
    const uint n_limit = causal ? min(N, q_offset + tile_max_q + 1u) : N;

    device const int8_t* kq_head = K_q + ulong(kv_head) * kv_stride * D;
    device const half* ks_head = K_s + ulong(kv_head) * kv_stride * 4u;
    device const int8_t* vq_head = V_q + ulong(kv_head) * kv_stride * D;
    device const half* vs_head = V_s + ulong(kv_head) * kv_stride * 4u;

    const uint k_local = tid >> 3u;
    const uint chunk16 = tid & 7u;
    const uint d0 = chunk16 * 16u;
    const uint grp = chunk16 >> 1u;

    uint4 rk_cur = uint4(0), rv_cur = uint4(0);
    half sk_cur = half(0), sv_cur = half(0);
    if (k_local < N) {
        rk_cur = reinterpret_cast<device const uint4*>(kq_head + ulong(k_local) * 128u + d0)[0];
        sk_cur = ks_head[ulong(k_local) * 4u + grp];
        rv_cur = reinterpret_cast<device const uint4*>(vq_head + ulong(k_local) * 128u + d0)[0];
        sv_cur = vs_head[ulong(k_local) * 4u + grp];
    }

    for (uint kb = 0; kb < n_limit; kb += 32u) {
        {
            char4 c0 = as_type<char4>(rk_cur.x), c1 = as_type<char4>(rk_cur.y);
            char4 c2 = as_type<char4>(rk_cur.z), c3 = as_type<char4>(rk_cur.w);
            half4 h0 = half4(c0) * sk_cur, h1 = half4(c1) * sk_cur, h2 = half4(c2) * sk_cur, h3 = half4(c3) * sk_cur;
            K_sh[(d0 +  0u) * 32u + k_local] = h0.x; K_sh[(d0 +  1u) * 32u + k_local] = h0.y;
            K_sh[(d0 +  2u) * 32u + k_local] = h0.z; K_sh[(d0 +  3u) * 32u + k_local] = h0.w;
            K_sh[(d0 +  4u) * 32u + k_local] = h1.x; K_sh[(d0 +  5u) * 32u + k_local] = h1.y;
            K_sh[(d0 +  6u) * 32u + k_local] = h1.z; K_sh[(d0 +  7u) * 32u + k_local] = h1.w;
            K_sh[(d0 +  8u) * 32u + k_local] = h2.x; K_sh[(d0 +  9u) * 32u + k_local] = h2.y;
            K_sh[(d0 + 10u) * 32u + k_local] = h2.z; K_sh[(d0 + 11u) * 32u + k_local] = h2.w;
            K_sh[(d0 + 12u) * 32u + k_local] = h3.x; K_sh[(d0 + 13u) * 32u + k_local] = h3.y;
            K_sh[(d0 + 14u) * 32u + k_local] = h3.z; K_sh[(d0 + 15u) * 32u + k_local] = h3.w;

            threadgroup half4* vd = reinterpret_cast<threadgroup half4*>(V_sh + k_local * 128u + d0);
            vd[0] = half4(as_type<char4>(rv_cur.x)) * sv_cur;
            vd[1] = half4(as_type<char4>(rv_cur.y)) * sv_cur;
            vd[2] = half4(as_type<char4>(rv_cur.z)) * sv_cur;
            vd[3] = half4(as_type<char4>(rv_cur.w)) * sv_cur;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_matrix<float, 8, 8> S_acc[4];
        S_acc[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        S_acc[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        S_acc[2] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        S_acc[3] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        #pragma clang loop unroll(full)
        for (uint d = 0; d < 16u; ++d) {
            simdgroup_matrix<half, 8, 8> kt0, kt1, kt2, kt3;
            simdgroup_load(kt0, K_sh + (d * 8u) * 32u +  0u, 32u);
            simdgroup_load(kt1, K_sh + (d * 8u) * 32u +  8u, 32u);
            simdgroup_load(kt2, K_sh + (d * 8u) * 32u + 16u, 32u);
            simdgroup_load(kt3, K_sh + (d * 8u) * 32u + 24u, 32u);
            simdgroup_multiply_accumulate(S_acc[0], Q_reg[d], kt0, S_acc[0]);
            simdgroup_multiply_accumulate(S_acc[1], Q_reg[d], kt1, S_acc[1]);
            simdgroup_multiply_accumulate(S_acc[2], Q_reg[d], kt2, S_acc[2]);
            simdgroup_multiply_accumulate(S_acc[3], Q_reg[d], kt3, S_acc[3]);
        }

        float block_m = -INFINITY;
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 4u; ++j) {
            float s0 = S_acc[j].thread_elements()[0];
            float s1 = S_acc[j].thread_elements()[1];
            int k0 = int(kb + j * 8u + col0_in_8);
            if (k0 >= my_lim)     s0 = -INFINITY;
            if (k0 + 1 >= my_lim) s1 = -INFINITY;
            S_acc[j].thread_elements()[0] = s0;
            S_acc[j].thread_elements()[1] = s1;
            block_m = max(block_m, max(s0, s1));
        }
        block_m = max(block_m, simd_shuffle_xor(block_m, 1));
        block_m = max(block_m, simd_shuffle_xor(block_m, 8));
        float new_m = max(m_row, block_m);
        float alpha = (m_row > -1e30f && new_m > -1e30f) ? fast::exp2(m_row - new_m) : 0.0f;

        if (alpha != 1.0f) {
            #pragma clang loop unroll(full)
            for (uint d = 0; d < 16u; ++d) {
                O_acc[d].thread_elements()[0] *= alpha;
                O_acc[d].thread_elements()[1] *= alpha;
            }
        }

        simdgroup_matrix<half, 8, 8> P_tile[4];
        float block_l = 0.0f;
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 4u; ++j) {
            float s0 = S_acc[j].thread_elements()[0];
            float s1 = S_acc[j].thread_elements()[1];
            float p0 = (s0 > -1e30f) ? fast::exp2(s0 - new_m) : 0.0f;
            float p1 = (s1 > -1e30f) ? fast::exp2(s1 - new_m) : 0.0f;
            P_tile[j].thread_elements()[0] = half(p0);
            P_tile[j].thread_elements()[1] = half(p1);
            block_l += p0 + p1;
        }
        block_l += simd_shuffle_xor(block_l, 1);
        block_l += simd_shuffle_xor(block_l, 8);
        l_row = l_row * alpha + block_l;
        m_row = new_m;

        {
            const uint gk_next = kb + 32u + k_local;
            if (gk_next < N) {
                rk_cur = reinterpret_cast<device const uint4*>(kq_head + ulong(gk_next) * 128u + d0)[0];
                sk_cur = ks_head[ulong(gk_next) * 4u + grp];
                rv_cur = reinterpret_cast<device const uint4*>(vq_head + ulong(gk_next) * 128u + d0)[0];
                sv_cur = vs_head[ulong(gk_next) * 4u + grp];
            } else {
                rk_cur = uint4(0); sk_cur = half(0);
                rv_cur = uint4(0); sv_cur = half(0);
            }
        }

        #pragma clang loop unroll(full)
        for (uint j = 0; j < 4u; ++j) {
            #pragma clang loop unroll(full)
            for (uint d = 0; d < 16u; d += 4u) {
                simdgroup_matrix<half, 8, 8> vt0, vt1, vt2, vt3;
                simdgroup_load(vt0, V_sh + (j * 8u * 128u) + (d + 0u) * 8u, 128u);
                simdgroup_load(vt1, V_sh + (j * 8u * 128u) + (d + 1u) * 8u, 128u);
                simdgroup_load(vt2, V_sh + (j * 8u * 128u) + (d + 2u) * 8u, 128u);
                simdgroup_load(vt3, V_sh + (j * 8u * 128u) + (d + 3u) * 8u, 128u);
                simdgroup_multiply_accumulate(O_acc[d + 0u], P_tile[j], vt0, O_acc[d + 0u]);
                simdgroup_multiply_accumulate(O_acc[d + 1u], P_tile[j], vt1, O_acc[d + 1u]);
                simdgroup_multiply_accumulate(O_acc[d + 2u], P_tile[j], vt2, O_acc[d + 2u]);
                simdgroup_multiply_accumulate(O_acc[d + 3u], P_tile[j], vt3, O_acc[d + 3u]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float inv_l = (l_row > 0.0f) ? (1.0f / l_row) : 0.0f;
    device half* o_ptr = Out + ulong(q_head) * M * D;
    if (q_tile * 16u + 16u <= M) {
        #pragma clang loop unroll(full)
        for (uint d = 0; d < 16u; ++d) {
            simdgroup_matrix<half, 8, 8> oh;
            oh.thread_elements()[0] = half(O_acc[d].thread_elements()[0] * inv_l);
            oh.thread_elements()[1] = half(O_acc[d].thread_elements()[1] * inv_l);
            simdgroup_store(oh, o_ptr + ulong(q_row_base) * D + d * 8u, D);
        }
    } else {
        for (uint phase = 0; phase < 2u; ++phase) {
            if ((sg >> 2u) == phase) {
                uint lsg = sg & 3u;
                #pragma clang loop unroll(full)
                for (uint d = 0; d < 16u; ++d) {
                    simdgroup_matrix<half, 8, 8> oh;
                    oh.thread_elements()[0] = half(O_acc[d].thread_elements()[0] * inv_l);
                    oh.thread_elements()[1] = half(O_acc[d].thread_elements()[1] * inv_l);
                    simdgroup_store(oh, V_sh + (lsg * 8u) * KS + d * 8u, KS);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if ((sg >> 2u) == phase) {
                uint lsg = sg & 3u;
                for (uint r = 0; r < 8u; ++r) {
                    if (q_row_base + r < M) {
                        for (uint c = lane; c < D; c += 32u) {
                            o_ptr[ulong(q_row_base + r) * D + c] = V_sh[(lsg * 8u + r) * KS + c];
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
"""


class AttnKernels:
    """Compiled Apple9 GQA-4:1 Metal attention kernels (singleton-friendly)."""

    def __init__(self) -> None:
        self._decode_16b_p1 = mx.fast.metal_kernel(
            name="lfm3_decode_16b_p1",
            input_names=["Q", "K", "V", "params"],
            output_names=["part_O", "part_ml"],
            source=_DECODE_16B_P1_SRC,
            header=_METAL_HEADER,
            ensure_row_contiguous=False,
        )
        self._decode_q8_p1 = mx.fast.metal_kernel(
            name="lfm3_decode_q8_p1",
            input_names=["Q", "K_q", "K_s", "V_q", "V_s", "params"],
            output_names=["part_O", "part_ml"],
            source=_DECODE_Q8_P1_SRC,
            header=_METAL_HEADER,
            ensure_row_contiguous=False,
        )
        self._verify_16b_p1 = mx.fast.metal_kernel(
            name="lfm3_verify_16b_p1",
            input_names=["Q", "K", "V", "params"],
            output_names=["part_O", "part_ml"],
            source=_VERIFY_16B_P1_SRC,
            header=_METAL_HEADER,
            ensure_row_contiguous=False,
        )
        self._verify_q8_p1 = mx.fast.metal_kernel(
            name="lfm3_verify_q8_p1",
            input_names=["Q", "K_q", "K_s", "V_q", "V_s", "params"],
            output_names=["part_O", "part_ml"],
            source=_VERIFY_Q8_P1_SRC,
            header=_METAL_HEADER,
            ensure_row_contiguous=False,
        )
        self._reduce_p2 = mx.fast.metal_kernel(
            name="lfm3_split_reduce_p2",
            input_names=["part_O", "part_ml", "params"],
            output_names=["O"],
            source=_SPLIT_REDUCE_P2_SRC,
            header=_METAL_HEADER,
            ensure_row_contiguous=True,
        )
        self._quant_chunk_q8 = mx.fast.metal_kernel(
            name="lfm3_quant_chunk_q8",
            input_names=["X", "params"],
            output_names=["X_q", "X_s"],
            source=_QUANTIZE_CHUNK_Q8_SRC,
            header=_METAL_HEADER,
            ensure_row_contiguous=True,
        )
        self._dequant_kv_q8 = mx.fast.metal_kernel(
            name="lfm3_dequant_kv_q8",
            input_names=["X_q", "X_s", "params"],
            output_names=["Out"],
            source=_DEQUANT_KV_Q8_SRC,
            header=_METAL_HEADER,
            ensure_row_contiguous=False,
        )
        self._prefill_q8_a1 = mx.fast.metal_kernel(
            name="lfm3_prefill_q8_a1",
            input_names=["Q", "K_q", "K_s", "V_q", "V_s", "params"],
            output_names=["Out"],
            source=_PREFILL_Q8_A1_SRC,
            header=_METAL_HEADER,
            ensure_row_contiguous=False,
        )

    @staticmethod
    def _fbits(val: float) -> int:
        return struct.unpack("<I", struct.pack("<f", float(val)))[0]

    def quantize_chunk_q8(self, x: mx.array) -> tuple[mx.array, mx.array]:
        """Quantize contiguous (1, 4, L, 128) fp16/bf16 chunk -> (int8, float16 scales)."""
        L = int(x.shape[2])
        params = mx.array([L], dtype=mx.uint32)
        xq, xs = self._quant_chunk_q8(
            inputs=[x, params],
            template=[("T", x.dtype)],
            grid=(L * 128, 4, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(1, 4, L, 128), (1, 4, L, 4)],
            output_dtypes=[mx.int8, mx.float16],
        )
        return xq, xs

    def dequant_kv_q8(self, x_q: mx.array, x_s: mx.array, n: int, kv_stride: int, out_dtype) -> mx.array:
        """Dequantize active [0..n) tokens of fixed-capacity Q8 cache -> packed (1, 4, n, 128) for Steel prefill."""
        params = mx.array([n, kv_stride], dtype=mx.uint32)
        (out,) = self._dequant_kv_q8(
            inputs=[x_q, x_s, params],
            template=[("T", out_dtype)],
            grid=(n * 128, 4, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(1, 4, n, 128)],
            output_dtypes=[out_dtype],
        )
        return out

    def attend_16b(self, q: mx.array, k_buf: mx.array, v_buf: mx.array, n: int, kv_stride: int, scale: float) -> mx.array:
        """M == 1 (A2) or 2 <= M <= 8 (A3) against fixed-capacity 16-bit KV buffer."""
        if q.dtype not in (mx.float16, mx.bfloat16): q = q.astype(mx.float16)  # A3's scratch areas overlap in 32 bits
        q = mx.contiguous(q)
        M = int(q.shape[2])
        dtype = q.dtype
        sc_u32 = self._fbits(scale)
        if M == 1:
            splits = min(64, max(1, (n + 127) // 128))
            p1 = mx.array([n, kv_stride, splits, sc_u32], dtype=mx.uint32)
            po, pml = self._decode_16b_p1(
                inputs=[q, k_buf, v_buf, p1],
                template=[("T", dtype)],
                grid=(splits * 128, 4, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(16, splits, 128), (16, splits, 2)],
                output_dtypes=[mx.float32, mx.float32],
            )
            (out,) = self._reduce_p2(
                inputs=[po, pml, mx.array([splits, 1], dtype=mx.uint32)],
                template=[("T", dtype)],
                grid=(128, 16, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(1, 16, 1, 128)],
                output_dtypes=[dtype],
            )
            return out
        splits = 64 if n >= 65536 else min(32, max(1, (n + 255) // 256))
        p1 = mx.array([M, n, kv_stride, splits, sc_u32], dtype=mx.uint32)
        po, pml = self._verify_16b_p1(
            inputs=[q, k_buf, v_buf, p1],
            template=[("T", dtype)],
            grid=(splits * 128, 4, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(16 * M, splits, 128), (16 * M, splits, 2)],
            output_dtypes=[mx.float32, mx.float32],
        )
        (out,) = self._reduce_p2(
            inputs=[po, pml, mx.array([splits, M], dtype=mx.uint32)],
            template=[("T", dtype)],
            grid=(128, 16 * M, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(1, 16, M, 128)],
            output_dtypes=[dtype],
        )
        return out

    def attend_q8(
        self, q: mx.array, k_q: mx.array, k_s: mx.array, v_q: mx.array, v_s: mx.array,
        n: int, kv_stride: int, scale: float,
    ) -> mx.array:
        """M == 1 (A2-Q8) or 2 <= M <= 8 (A3-Q8) directly against fixed-capacity 8-bit KV cache."""
        if q.dtype not in (mx.float16, mx.bfloat16): q = q.astype(mx.float16)  # A3's scratch areas overlap in 32 bits
        q = mx.contiguous(q)
        M = int(q.shape[2])
        dtype = q.dtype
        sc_u32 = self._fbits(scale)
        if M == 1:
            splits = min(64, max(1, (n + 127) // 128))
            p1 = mx.array([n, kv_stride, splits, sc_u32], dtype=mx.uint32)
            po, pml = self._decode_q8_p1(
                inputs=[q, k_q, k_s, v_q, v_s, p1],
                template=[("T", dtype)],
                grid=(splits * 128, 4, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(16, splits, 128), (16, splits, 2)],
                output_dtypes=[mx.float32, mx.float32],
            )
            (out,) = self._reduce_p2(
                inputs=[po, pml, mx.array([splits, 1], dtype=mx.uint32)],
                template=[("T", dtype)],
                grid=(128, 16, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(1, 16, 1, 128)],
                output_dtypes=[dtype],
            )
            return out
        splits = 64 if n >= 65536 else min(32, max(1, (n + 255) // 256))
        p1 = mx.array([M, n, kv_stride, splits, sc_u32], dtype=mx.uint32)
        po, pml = self._verify_q8_p1(
            inputs=[q, k_q, k_s, v_q, v_s, p1],
            template=[("T", dtype)],
            grid=(splits * 128, 4, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(16 * M, splits, 128), (16 * M, splits, 2)],
            output_dtypes=[mx.float32, mx.float32],
        )
        (out,) = self._reduce_p2(
            inputs=[po, pml, mx.array([splits, M], dtype=mx.uint32)],
            template=[("T", dtype)],
            grid=(128, 16 * M, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(1, 16, M, 128)],
            output_dtypes=[dtype],
        )
        return out

    def attend_prefill_q8(
        self, q: mx.array, k_q: mx.array, k_s: mx.array, v_q: mx.array, v_s: mx.array,
        n: int, kv_stride: int, scale: float, causal: bool = True, q_offset: int | None = None,
    ) -> mx.array:
        """M > 8 (A1-Q8) direct-Q8 shared-KV prefill attention (2.87 TF alone / 2.86 TF under DRAM load)."""
        out_dtype = mx.bfloat16 if q.dtype == mx.bfloat16 else mx.float16
        q16 = mx.contiguous(q.astype(mx.float16) if q.dtype != mx.float16 else q)
        M = int(q16.shape[2])
        q_off = (n - M) if q_offset is None else int(q_offset)
        params = mx.array([M, n, kv_stride, q_off, 1 if causal else 0, self._fbits(scale)], dtype=mx.uint32)
        n_tiles = (M + 15) // 16
        (out,) = self._prefill_q8_a1(
            inputs=[q16, k_q, k_s, v_q, v_s, params],
            grid=(n_tiles * 256, 4, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(1, 16, M, 128)],
            output_dtypes=[mx.float16],
        )
        return out.astype(out_dtype) if out_dtype != mx.float16 else out


_SINGLETON: AttnKernels | None = None


def get_attn_kernels() -> AttnKernels:
    global _SINGLETON
    if _SINGLETON is None:
        _SINGLETON = AttnKernels()
    return _SINGLETON


def verify_metal_syntax_offline() -> None:
    """Offline xcrun metal syntax check on CPU (zero GPU)."""
    stubs = _METAL_HEADER + "\n"
    for suffix, ctype in (("fp16", "half"), ("bf16", "bfloat")):
        stubs += f"""
template <typename T> kernel void t_d16_{suffix}(device const T* Q [[buffer(0)]], device const T* K [[buffer(1)]], device const T* V [[buffer(2)]], device const uint* params [[buffer(3)]], device float* part_O [[buffer(4)]], device float* part_ml [[buffer(5)]], uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]], uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{ {_DECODE_16B_P1_SRC} }}
template [[host_name("d16_{suffix}")]] kernel void t_d16_{suffix}<{ctype}>(device const {ctype}*, device const {ctype}*, device const {ctype}*, device const uint*, device float*, device float*, uint3, uint, uint);
template <typename T> kernel void t_dq8_{suffix}(device const T* Q [[buffer(0)]], device const char* K_q [[buffer(1)]], device const half* K_s [[buffer(2)]], device const char* V_q [[buffer(3)]], device const half* V_s [[buffer(4)]], device const uint* params [[buffer(5)]], device float* part_O [[buffer(6)]], device float* part_ml [[buffer(7)]], uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]], uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{ {_DECODE_Q8_P1_SRC} }}
template [[host_name("dq8_{suffix}")]] kernel void t_dq8_{suffix}<{ctype}>(device const {ctype}*, device const char*, device const half*, device const char*, device const half*, device const uint*, device float*, device float*, uint3, uint, uint);
template <typename T> kernel void t_v16_{suffix}(device const T* Q [[buffer(0)]], device const T* K [[buffer(1)]], device const T* V [[buffer(2)]], device const uint* params [[buffer(3)]], device float* part_O [[buffer(4)]], device float* part_ml [[buffer(5)]], uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]], uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]], uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{ {_VERIFY_16B_P1_SRC} }}
template [[host_name("v16_{suffix}")]] kernel void t_v16_{suffix}<{ctype}>(device const {ctype}*, device const {ctype}*, device const {ctype}*, device const uint*, device float*, device float*, uint3, uint3, uint, uint);
template <typename T> kernel void t_vq8_{suffix}(device const T* Q [[buffer(0)]], device const char* K_q [[buffer(1)]], device const half* K_s [[buffer(2)]], device const char* V_q [[buffer(3)]], device const half* V_s [[buffer(4)]], device const uint* params [[buffer(5)]], device float* part_O [[buffer(6)]], device float* part_ml [[buffer(7)]], uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]], uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]], uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{ {_VERIFY_Q8_P1_SRC} }}
template [[host_name("vq8_{suffix}")]] kernel void t_vq8_{suffix}<{ctype}>(device const {ctype}*, device const char*, device const half*, device const char*, device const half*, device const uint*, device float*, device float*, uint3, uint3, uint, uint);
template <typename T> kernel void t_p2_{suffix}(device const float* part_O [[buffer(0)]], device const float* part_ml [[buffer(1)]], device const uint* params [[buffer(2)]], device T* O [[buffer(3)]], uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]]) {{ {_SPLIT_REDUCE_P2_SRC} }}
template [[host_name("p2_{suffix}")]] kernel void t_p2_{suffix}<{ctype}>(device const float*, device const float*, device const uint*, device {ctype}*, uint3, uint3);
template <typename T> kernel void t_qch_{suffix}(device const T* X [[buffer(0)]], device const uint* params [[buffer(1)]], device char* X_q [[buffer(2)]], device half* X_s [[buffer(3)]], uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]], uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{ {_QUANTIZE_CHUNK_Q8_SRC} }}
template [[host_name("qch_{suffix}")]] kernel void t_qch_{suffix}<{ctype}>(device const {ctype}*, device const uint*, device char*, device half*, uint3, uint, uint);
template <typename T> kernel void t_dqk_{suffix}(device const char* X_q [[buffer(0)]], device const half* X_s [[buffer(1)]], device const uint* params [[buffer(2)]], device T* Out [[buffer(3)]], uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]], uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{ {_DEQUANT_KV_Q8_SRC} }}
template [[host_name("dqk_{suffix}")]] kernel void t_dqk_{suffix}<{ctype}>(device const char*, device const half*, device const uint*, device {ctype}*, uint3, uint, uint);
"""
    stubs += f"""
kernel void t_a1_q8(device const half* Q [[buffer(0)]], device const int8_t* K_q [[buffer(1)]], device const half* K_s [[buffer(2)]], device const int8_t* V_q [[buffer(3)]], device const half* V_s [[buffer(4)]], device const uint* params [[buffer(5)]], device half* Out [[buffer(6)]], uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]], uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]], uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{ {_PREFILL_Q8_A1_SRC} }}
"""
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "check.metal"
        air = Path(td) / "check.air"
        src.write_text(stubs)
        res = subprocess.run(["xcrun", "metal", "-O3", "-std=metal3.2", "-Wall", "-Wextra", "-c", str(src), "-o", str(air)], capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(res.stderr)
        if res.stderr.strip():
            print("Warnings:\n" + res.stderr)
        print("engine/kernels_attn.py OFFLINE METAL CHECK PASSED (7 kernels x FP16/BF16, 0 errors)!")


if __name__ == "__main__":
    verify_metal_syntax_offline()
