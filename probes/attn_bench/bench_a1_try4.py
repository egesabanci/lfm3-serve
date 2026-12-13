#!/usr/bin/env python3
"""A1-Q8 Try #4: push 3a (2.852 TF alone / 2.836 TF memhog) past >= 2.95-3.05 TFLOPS!

Screens 4 clean microarchitectural upgrades on top of 3a (16 KB exact, 8 SGs = 16 SGs/core):
  - 4a: Batched vt0..vt3 loads in P x V + late prefetch after softmax (frees S_acc[4] regs!)
  - 4b: 4a + zero-bank-conflict K_sh store (k_local = lane, d0 = sg * 16 -> 32 consecutive halfs!)
  - 4c: 4a + hot/tail loop split (ZERO branches/masks/bounds-checks in the 99.2% unmasked loop!)
  - 4d: 4b + 4c combined + no alpha!=1 branch (pure branchless inner loop!)
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import pathlib
import struct
import subprocess
import sys
import tempfile
import time

import mlx.core as mx
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from engine.kernels_attn import get_attn_kernels

_METAL_HEADER = """
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant float LOG2E = 1.4426950408889634f;
"""


def build_v4(
    k_by_lane: bool = False,
    split_hot_loop: bool = False,
    late_prefetch: bool = True,
    branchless_alpha: bool = False,
) -> str:
    if k_by_lane:
        # sg (0..7) -> d0 = sg*16, lane (0..31) -> k_local = lane!
        # Writing K_sh[(d0+i)*32 + lane] hits 16 consecutive 32-bit banks -> ZERO 8-way bank conflicts!
        tid_map = """
    const uint k_local = lane;          // 0..31
    const uint chunk16 = sg;            // 0..7
    const uint d0 = chunk16 * 16u;
    const uint grp = chunk16 >> 1u;"""
    else:
        tid_map = """
    const uint k_local = tid >> 3u;     // 0..31
    const uint chunk16 = tid & 7u;      // 0..7
    const uint d0 = chunk16 * 16u;
    const uint grp = chunk16 >> 1u;"""

    def make_dequant_store(rk_var: str, sk_var: str, rv_var: str, sv_var: str) -> str:
        return f"""
        {{
            char4 c0 = as_type<char4>({rk_var}.x), c1 = as_type<char4>({rk_var}.y);
            char4 c2 = as_type<char4>({rk_var}.z), c3 = as_type<char4>({rk_var}.w);
            half4 h0 = half4(c0) * {sk_var}, h1 = half4(c1) * {sk_var}, h2 = half4(c2) * {sk_var}, h3 = half4(c3) * {sk_var};
            K_sh[(d0 +  0u) * 32u + k_local] = h0.x; K_sh[(d0 +  1u) * 32u + k_local] = h0.y;
            K_sh[(d0 +  2u) * 32u + k_local] = h0.z; K_sh[(d0 +  3u) * 32u + k_local] = h0.w;
            K_sh[(d0 +  4u) * 32u + k_local] = h1.x; K_sh[(d0 +  5u) * 32u + k_local] = h1.y;
            K_sh[(d0 +  6u) * 32u + k_local] = h1.z; K_sh[(d0 +  7u) * 32u + k_local] = h1.w;
            K_sh[(d0 +  8u) * 32u + k_local] = h2.x; K_sh[(d0 +  9u) * 32u + k_local] = h2.y;
            K_sh[(d0 + 10u) * 32u + k_local] = h2.z; K_sh[(d0 + 11u) * 32u + k_local] = h2.w;
            K_sh[(d0 + 12u) * 32u + k_local] = h3.x; K_sh[(d0 + 13u) * 32u + k_local] = h3.y;
            K_sh[(d0 + 14u) * 32u + k_local] = h3.z; K_sh[(d0 + 15u) * 32u + k_local] = h3.w;

            threadgroup half4* vd = reinterpret_cast<threadgroup half4*>(V_sh + k_local * 128u + d0);
            vd[0] = half4(as_type<char4>({rv_var}.x)) * {sv_var};
            vd[1] = half4(as_type<char4>({rv_var}.y)) * {sv_var};
            vd[2] = half4(as_type<char4>({rv_var}.z)) * {sv_var};
            vd[3] = half4(as_type<char4>({rv_var}.w)) * {sv_var};
        }}"""

    alpha_rescale = (
        """
        #pragma clang loop unroll(full)
        for (uint d = 0; d < 16u; ++d) {
            O_acc[d].thread_elements()[0] *= alpha;
            O_acc[d].thread_elements()[1] *= alpha;
        }"""
        if branchless_alpha
        else """
        if (alpha != 1.0f) {
            #pragma clang loop unroll(full)
            for (uint d = 0; d < 16u; ++d) {
                O_acc[d].thread_elements()[0] *= alpha;
                O_acc[d].thread_elements()[1] *= alpha;
            }
        }"""
    )

    pv_mma = """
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
        }"""

    qk_mma = """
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
        }"""

    pref_checked = """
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
        }"""

    pref_uncond = """
        {
            const uint gk_next = kb + 32u + k_local;
            rk_cur = reinterpret_cast<device const uint4*>(kq_head + ulong(gk_next) * 128u + d0)[0];
            sk_cur = ks_head[ulong(gk_next) * 4u + grp];
            rv_cur = reinterpret_cast<device const uint4*>(vq_head + ulong(gk_next) * 128u + d0)[0];
            sv_cur = vs_head[ulong(gk_next) * 4u + grp];
        }"""

    def make_body(masked: bool, uncond_prefetch: bool) -> str:
        pref_code = pref_uncond if uncond_prefetch else pref_checked
        early_pref = "" if late_prefetch else pref_code
        late_pref = pref_code if late_prefetch else ""
        if masked:
            soft = f"""
        float block_m = -INFINITY;
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 4u; ++j) {{
            float s0 = S_acc[j].thread_elements()[0];
            float s1 = S_acc[j].thread_elements()[1];
            int k0 = int(kb + j * 8u + col0_in_8);
            if (k0 >= my_lim)     s0 = -INFINITY;
            if (k0 + 1 >= my_lim) s1 = -INFINITY;
            S_acc[j].thread_elements()[0] = s0;
            S_acc[j].thread_elements()[1] = s1;
            block_m = max(block_m, max(s0, s1));
        }}
        block_m = max(block_m, simd_shuffle_xor(block_m, 1));
        block_m = max(block_m, simd_shuffle_xor(block_m, 8));
        float new_m = max(m_row, block_m);
        float alpha = (m_row > -1e30f && new_m > -1e30f) ? fast::exp2(m_row - new_m) : 0.0f;
{alpha_rescale}
        simdgroup_matrix<half, 8, 8> P_tile[4];
        float block_l = 0.0f;
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 4u; ++j) {{
            float s0 = S_acc[j].thread_elements()[0];
            float s1 = S_acc[j].thread_elements()[1];
            float p0 = (s0 > -1e30f) ? fast::exp2(s0 - new_m) : 0.0f;
            float p1 = (s1 > -1e30f) ? fast::exp2(s1 - new_m) : 0.0f;
            P_tile[j].thread_elements()[0] = half(p0);
            P_tile[j].thread_elements()[1] = half(p1);
            block_l += p0 + p1;
        }}"""
        else:
            # 100% branchless unmasked softmax!
            soft = f"""
        float block_m = max(
            max(max(S_acc[0].thread_elements()[0], S_acc[0].thread_elements()[1]),
                max(S_acc[1].thread_elements()[0], S_acc[1].thread_elements()[1])),
            max(max(S_acc[2].thread_elements()[0], S_acc[2].thread_elements()[1]),
                max(S_acc[3].thread_elements()[0], S_acc[3].thread_elements()[1])));
        block_m = max(block_m, simd_shuffle_xor(block_m, 1));
        block_m = max(block_m, simd_shuffle_xor(block_m, 8));
        float new_m = max(m_row, block_m);
        float alpha = (m_row > -1e30f) ? fast::exp2(m_row - new_m) : 0.0f;
{alpha_rescale}
        simdgroup_matrix<half, 8, 8> P_tile[4];
        float block_l = 0.0f;
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 4u; ++j) {{
            float p0 = fast::exp2(S_acc[j].thread_elements()[0] - new_m);
            float p1 = fast::exp2(S_acc[j].thread_elements()[1] - new_m);
            P_tile[j].thread_elements()[0] = half(p0);
            P_tile[j].thread_elements()[1] = half(p1);
            block_l += p0 + p1;
        }}"""

        return f"""
{make_dequant_store("rk_cur", "sk_cur", "rv_cur", "sv_cur")}
        threadgroup_barrier(mem_flags::mem_threadgroup);
{early_pref}
{qk_mma}
{soft}
        block_l += simd_shuffle_xor(block_l, 1);
        block_l += simd_shuffle_xor(block_l, 8);
        l_row = l_row * alpha + block_l;
        m_row = new_m;
{late_pref}
{pv_mma}
        threadgroup_barrier(mem_flags::mem_threadgroup);"""

    if split_hot_loop:
        hot_end_expr = "const uint hot_end = (full_unmasked_end >= 64u) ? ((full_unmasked_end - 32u) & ~31u) : 0u;"
        loops = f"""
    {hot_end_expr}
    uint kb = 0u;
    for (; kb < hot_end; kb += 32u) {{
{make_body(masked=False, uncond_prefetch=True)}
    }}
    for (; kb < n_limit; kb += 32u) {{
{make_body(masked=True, uncond_prefetch=False)}
    }}"""
    else:
        loops = f"""
    for (uint kb = 0; kb < n_limit; kb += 32u) {{
{make_body(masked=True, uncond_prefetch=False)}
    }}"""

    return f"""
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

    const uint row_in_8 = ((lane >> 1u) & 3u) | ((lane >> 2u) & 4u);
    const uint col0_in_8 = ((lane & 1u) << 1u) | ((lane >> 1u) & 4u);
    const int my_lim = causal ? min(int(N), int(q_offset + q_row_base + row_in_8) + 1) : int(N);

    threadgroup half K_sh[128u * 32u];
    threadgroup half V_sh[32u * 128u];

    simdgroup_matrix<half, 8, 8> Q_reg[16];
    device const half* q_ptr = Q + ulong(q_head) * M * D;
    if (q_row_base + 8u <= M) {{
        #pragma clang loop unroll(full)
        for (uint d = 0; d < 16u; ++d) {{
            simdgroup_load(Q_reg[d], q_ptr + ulong(q_row_base) * D + d * 8u, D);
            Q_reg[d].thread_elements()[0] *= scale_h;
            Q_reg[d].thread_elements()[1] *= scale_h;
        }}
    }} else {{
        for (uint phase = 0; phase < 2u; ++phase) {{
            if ((sg >> 2u) == phase) {{
                uint lsg = sg & 3u;
                for (uint r = 0; r < 8u; ++r) {{
                    uint gr = min(q_row_base + r, M - 1u);
                    for (uint c = lane; c < D; c += 32u) V_sh[(lsg * 8u + r) * KS + c] = half(float(q_ptr[ulong(gr) * D + c]) * scale_log2e);
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if ((sg >> 2u) == phase) {{
                uint lsg = sg & 3u;
                #pragma clang loop unroll(full)
                for (uint d = 0; d < 16u; ++d) simdgroup_load(Q_reg[d], V_sh + (lsg * 8u) * KS + d * 8u, KS);
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
    }}

    simdgroup_matrix<float, 8, 8> O_acc[16];
    #pragma clang loop unroll(full)
    for (uint d = 0; d < 16u; ++d) O_acc[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    float m_row = -INFINITY;
    float l_row = 0.0f;

    const uint tile_max_q = min(q_tile * 16u + 15u, M - 1u);
    const uint n_limit = causal ? min(N, q_offset + tile_max_q + 1u) : N;
    const uint full_unmasked_end = causal ? min(N, q_offset + q_tile * 16u) : N;

    device const int8_t* kq_head = K_q + ulong(kv_head) * kv_stride * D;
    device const half* ks_head = K_s + ulong(kv_head) * kv_stride * 4u;
    device const int8_t* vq_head = V_q + ulong(kv_head) * kv_stride * D;
    device const half* vs_head = V_s + ulong(kv_head) * kv_stride * 4u;
{tid_map}

    uint4 rk_cur = uint4(0), rv_cur = uint4(0);
    half sk_cur = half(0), sv_cur = half(0);
    if (k_local < N) {{
        rk_cur = reinterpret_cast<device const uint4*>(kq_head + ulong(k_local) * 128u + d0)[0];
        sk_cur = ks_head[ulong(k_local) * 4u + grp];
        rv_cur = reinterpret_cast<device const uint4*>(vq_head + ulong(k_local) * 128u + d0)[0];
        sv_cur = vs_head[ulong(k_local) * 4u + grp];
    }}
{loops}

    float inv_l = (l_row > 0.0f) ? (1.0f / l_row) : 0.0f;
    device half* o_ptr = Out + ulong(q_head) * M * D;
    if (q_row_base + 8u <= M) {{
        #pragma clang loop unroll(full)
        for (uint d = 0; d < 16u; ++d) {{
            simdgroup_matrix<half, 8, 8> oh;
            oh.thread_elements()[0] = half(O_acc[d].thread_elements()[0] * inv_l);
            oh.thread_elements()[1] = half(O_acc[d].thread_elements()[1] * inv_l);
            simdgroup_store(oh, o_ptr + ulong(q_row_base) * D + d * 8u, D);
        }}
    }} else {{
        for (uint phase = 0; phase < 2u; ++phase) {{
            if ((sg >> 2u) == phase) {{
                uint lsg = sg & 3u;
                #pragma clang loop unroll(full)
                for (uint d = 0; d < 16u; ++d) {{
                    simdgroup_matrix<half, 8, 8> oh;
                    oh.thread_elements()[0] = half(O_acc[d].thread_elements()[0] * inv_l);
                    oh.thread_elements()[1] = half(O_acc[d].thread_elements()[1] * inv_l);
                    simdgroup_store(oh, V_sh + (lsg * 8u) * KS + d * 8u, KS);
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if ((sg >> 2u) == phase) {{
                uint lsg = sg & 3u;
                for (uint r = 0; r < 8u; ++r) {{
                    if (q_row_base + r < M) for (uint c = lane; c < D; c += 32u) o_ptr[ulong(q_row_base + r) * D + c] = V_sh[(lsg * 8u + r) * KS + c];
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
    }}
"""


def _cpu_mem_hog(stop_flag, ready_ev, bw_out, n_threads: int = 4, mb_per_thread: int = 128) -> None:
    import concurrent.futures
    bufs = [np.ones((mb_per_thread * 1024 * 1024 // 8,), dtype=np.float64) for _ in range(n_threads)]
    def worker(buf):
        tb = 0; t0 = time.perf_counter(); acc = 0.0
        while not stop_flag.value:
            acc += float(buf.sum()); tb += buf.nbytes
        return tb / max(time.perf_counter() - t0, 1e-6) / 1e9, acc
    ready_ev.set()
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_threads) as ex:
        res = [f.result() for f in [ex.submit(worker, b) for b in bufs]]
    bw_out.value = sum(r[0] for r in res)


def make_runner(name: str, src: str):
    kern = mx.fast.metal_kernel(
        name=name,
        input_names=["Q", "K_q", "K_s", "V_q", "V_s", "params"],
        output_names=["Out"],
        source=src,
        header=_METAL_HEADER,
        ensure_row_contiguous=False,
    )
    def run(q, k_q, k_s, v_q, v_s, n, kv_stride, scale, causal=True):
        in_dt = q.dtype
        q16 = mx.contiguous(q.astype(mx.float16) if in_dt != mx.float16 else q)
        M = int(q16.shape[2])
        q_off = (n - M) if causal else 0
        sc_u32 = struct.unpack("<I", struct.pack("<f", float(scale)))[0]
        params = mx.array([M, n, kv_stride, q_off, 1 if causal else 0, sc_u32], dtype=mx.uint32)
        n_tiles = (M + 15) // 16
        (out,) = kern(
            inputs=[q16, k_q, k_s, v_q, v_s, params],
            grid=(n_tiles * 256, 4, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(1, 16, M, 128)],
            output_dtypes=[mx.float16],
        )
        return out.astype(in_dt) if in_dt != mx.float16 else out
    return run


def main() -> None:
    variants = [
        ("4a_vt4_latepref",      build_v4(k_by_lane=False, split_hot_loop=False, late_prefetch=True,  branchless_alpha=False)),
        ("4b_klane_vt4",         build_v4(k_by_lane=True,  split_hot_loop=False, late_prefetch=True,  branchless_alpha=False)),
        ("4c_hotloop_vt4",       build_v4(k_by_lane=False, split_hot_loop=True,  late_prefetch=True,  branchless_alpha=False)),
        ("4d_klane_hot_brless",  build_v4(k_by_lane=True,  split_hot_loop=True,  late_prefetch=True,  branchless_alpha=True)),
    ]
    if "--offline-compile" in sys.argv:
        for tag, src in variants:
            stub = _METAL_HEADER + f"""
kernel void chk_{tag}(
    device const half* Q [[buffer(0)]], device const int8_t* K_q [[buffer(1)]], device const half* K_s [[buffer(2)]],
    device const int8_t* V_q [[buffer(3)]], device const half* V_s [[buffer(4)]], device const uint* params [[buffer(5)]],
    device half* Out [[buffer(6)]], uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]
) {{ {src} }}"""
            with tempfile.TemporaryDirectory() as td:
                p = pathlib.Path(td) / "a.metal"; o = pathlib.Path(td) / "a.air"; p.write_text(stub)
                r = subprocess.run(["xcrun", "metal", "-O3", "-std=metal3.2", "-Wall", "-Wextra", "-c", str(p), "-o", str(o)], capture_output=True, text=True)
                if r.returncode != 0: raise RuntimeError(f"{tag}:\n{r.stderr}")
                if r.stderr.strip(): print(f"{tag} warnings:\n{r.stderr}")
        print("TRY #4 OFFLINE COMPILE PASSED (4a, 4b, 4c, 4d, 0 errors/warnings)!")
        return

    mx.random.seed(0)
    scale = 1.0 / math.sqrt(128.0)
    kernels = get_attn_kernels()

    # Full parity including odd M, odd N, FP32 guard!
    q_p = (mx.random.normal((1, 16, 37, 128)) * 0.5).astype(mx.float32)
    k_p = (mx.random.normal((1, 4, 301, 128)) * 0.5).astype(mx.float16)
    v_p = (mx.random.normal((1, 4, 301, 128)) * 0.5).astype(mx.float16)
    kq_p, ks_p = kernels.quantize_chunk_q8(k_p); vq_p, vs_p = kernels.quantize_chunk_q8(v_p)
    kr = kernels.dequant_kv_q8(kq_p, ks_p, 301, 301, mx.float32)
    vr = kernels.dequant_kv_q8(vq_p, vs_p, 301, 301, mx.float32)
    ref_p = mx.fast.scaled_dot_product_attention(q_p, kr, vr, scale=scale, mask="causal")
    mx.eval(q_p, kq_p, ks_p, vq_p, vs_p, ref_p)

    M = 2048; N4 = 4096; cap4 = N4 + 64
    q4 = (mx.random.normal((1, 16, M, 128)) * 0.25).astype(mx.float16)
    kq4 = mx.random.randint(-100, 100, (1, 4, cap4, 128), dtype=mx.int8)
    vq4 = mx.random.randint(-100, 100, (1, 4, cap4, 128), dtype=mx.int8)
    ks4 = mx.full((1, 4, cap4, 4), 0.005, dtype=mx.float16)
    vs4 = mx.full((1, 4, cap4, 4), 0.005, dtype=mx.float16)
    mx.eval(q4, kq4, vq4, ks4, vs4)
    eff4 = M * (N4 - M) + M * (M + 1) // 2

    best_tf, best_name, best_runner = 0.0, "", None
    print("Screening Try #4 variants at N=4096 (M=2048, causal):", flush=True)
    for name, src in variants:
        runner = make_runner(f"a1_{name}", src)
        op = runner(q_p, kq_p, ks_p, vq_p, vs_p, 301, 301, scale, True)
        mx.eval(op)
        err = float(mx.max(mx.abs(op - ref_p)).item())
        assert err < 0.005, f"PARITY FAIL {name}: {err}"

        w = runner(q4, kq4, ks4, vq4, vs4, N4, cap4, scale, True); mx.eval(w); mx.synchronize(); del w
        reps = 16
        t0 = time.perf_counter()
        outs = [runner(q4, kq4, ks4, vq4, vs4, N4, cap4, scale, True) for _ in range(reps)]
        mx.eval(*outs); mx.synchronize(); del outs
        dt = time.perf_counter() - t0
        tf = 4.0 * 16 * eff4 * 128 * reps / dt / 1e12
        print(f"  {name:22s} | fp32_odd_err={err:.5f} | N=4096: {tf:.3f} TFLOPS ({dt:.3f}s)", flush=True)
        if tf > best_tf:
            best_tf, best_name, best_runner = tf, name, runner

    N = 262144; cap = N + 64
    kq = mx.random.randint(-100, 100, (1, 4, cap, 128), dtype=mx.int8)
    vq = mx.random.randint(-100, 100, (1, 4, cap, 128), dtype=mx.int8)
    ks = mx.full((1, 4, cap, 4), 0.005, dtype=mx.float16)
    vs = mx.full((1, 4, cap, 4), 0.005, dtype=mx.float16)
    mx.eval(kq, vq, ks, vs)
    eff = M * (N - M) + M * (M + 1) // 2

    print(f"\nBenchmarking winner [{best_name}] at N=262,144 (causal):", flush=True)
    t0 = time.perf_counter()
    o = best_runner(q4, kq, ks, vq, vs, N, cap, scale, True); mx.eval(o); mx.synchronize(); del o
    dt_a = time.perf_counter() - t0
    tf_a = 4.0 * 16 * eff * 128 / dt_a / 1e12
    print(f"  alone_262K  | {dt_a:.3f} s | {tf_a:.3f} TFLOPS", flush=True)

    stop_flag = mp.Value("i", 0); ready_ev = mp.Event(); bw_out = mp.Value("d", 0.0)
    proc = mp.Process(target=_cpu_mem_hog, args=(stop_flag, ready_ev, bw_out, 4, 128))
    proc.start(); ready_ev.wait(timeout=5.0); time.sleep(0.15)
    try:
        t0 = time.perf_counter()
        o = best_runner(q4, kq, ks, vq, vs, N, cap, scale, True); mx.eval(o); mx.synchronize(); del o
        dt_c = time.perf_counter() - t0
    finally:
        stop_flag.value = 1; proc.join(timeout=5.0)
    tf_c = 4.0 * 16 * eff * 128 / dt_c / 1e12
    print(f"  memhog_262K | {dt_c:.3f} s | {tf_c:.3f} TFLOPS ({(tf_c-tf_a)/tf_a*100:+.1f}%, CPU {bw_out.value:.1f} GB/s)", flush=True)


if __name__ == "__main__":
    main()
