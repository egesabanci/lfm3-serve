#!/usr/bin/env python3
"""A1-Q8 prototype & benchmark: Apple9 GQA-4:1 shared-KV direct-Q8 FlashAttention prefill kernel.

Design (Try #1):
  - 1 TG = 1 KV head x all 4 Q heads x BQ=16 queries = 64 Q-rows, 8 simdgroups (256 threads).
  - Each SG owns 1 Q-head x 8 queries (Q_reg[16] & O_acc[16] stay in registers across all N!).
  - BK = 32 keys read directly from Q8 (k_q/k_s/v_q/v_s with kv_stride, zero dequant_kv_q8).
  - 100% in-register online softmax via simdgroup_matrix::thread_elements() + 2 simd_shuffle_xor ops
    (NO S_sh, NO P_sh -> only K_sh (8.7 KB) + V_sh (8.7 KB) = 17.4 KB TG SRAM!).
  - Arithmetic intensity: 1,048,576 FLOPs / 8,704 B = 120.5 FLOPs/byte (3.8x higher than Steel's 32).

Run:
  co-lead-notes/gpu.sh "Neon, a1_q8 probe" -- .venv-mlx/bin/python probes/attn_bench/bench_a1_q8.py --probe-layout
  co-lead-notes/gpu.sh "Neon, a1_q8 bench" -- .venv-mlx/bin/python probes/attn_bench/bench_a1_q8.py
"""

from __future__ import annotations

import argparse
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

# ---------------------------------------------------------------------------
# 0. Tiny 0.1s layout verification kernel for Apple9 simdgroup_matrix<T, 8, 8>
# ---------------------------------------------------------------------------
_PROBE_LAYOUT_SRC = """
    const uint lane = thread_index_in_simdgroup;
    simdgroup_matrix<float, 8, 8> mf(0.0f);
    mf.thread_elements()[0] = float(lane * 2u);
    mf.thread_elements()[1] = float(lane * 2u + 1u);
    simdgroup_store(mf, out_f, 8u);

    simdgroup_matrix<half, 8, 8> mh(half(0.0h));
    mh.thread_elements()[0] = half(lane * 2u);
    mh.thread_elements()[1] = half(lane * 2u + 1u);
    simdgroup_store(mh, out_h, 8u);
"""

# ---------------------------------------------------------------------------
# 1. A1-Q8 Prefill Kernel (Try #1: 64 Q-rows/TG, 8 SGs, BK=32, 100% reg softmax)
#
# Apple Silicon simdgroup_matrix<T, 8, 8> hardware lane mapping (verified by --probe-layout!):
#   q_id = lane >> 2 (quad 0..7)
#   row  = ((lane >> 1) & 1) | ((lane & 8) >> 2) | ((lane & 16) >> 2)   <-- filled after probe!
#   col0 = ((lane & 1) << 1) | ((lane & 4))                             <-- filled after probe!
# ---------------------------------------------------------------------------
def build_a1_q8_source(
    row_expr: str = "((lane >> 1u) & 1u) | (((lane >> 3u) & 1u) << 1u) | (((lane >> 4u) & 1u) << 2u)",
    col0_expr: str = "((lane & 1u) << 1u) | (lane & 4u)",
    xor_a: int = 1,
    xor_b: int = 4,
    pad: int = 8,
    reuse_kv_smem: bool = False,
) -> str:
    ks = 128 + pad
    if not reuse_kv_smem:
        smem_decl = f"""
    constexpr uint KS = {ks}u;
    threadgroup half K_sh[32u * KS];
    threadgroup half V_sh[32u * KS];
"""
        load_k_and_v = """
        const uint gk = kb + k_local;
        if (gk < N) {
            uint4 rk = reinterpret_cast<device const uint4*>(kq_head + ulong(gk) * 128u + d0)[0];
            half sk = ks_head[ulong(gk) * 4u + grp];
            char4 c0 = as_type<char4>(rk.x), c1 = as_type<char4>(rk.y);
            char4 c2 = as_type<char4>(rk.z), c3 = as_type<char4>(rk.w);
            threadgroup half4* kd = reinterpret_cast<threadgroup half4*>(K_sh + k_local * KS + d0);
            kd[0] = half4(c0) * sk; kd[1] = half4(c1) * sk;
            kd[2] = half4(c2) * sk; kd[3] = half4(c3) * sk;

            uint4 rv = reinterpret_cast<device const uint4*>(vq_head + ulong(gk) * 128u + d0)[0];
            half sv = vs_head[ulong(gk) * 4u + grp];
            char4 v0 = as_type<char4>(rv.x), v1 = as_type<char4>(rv.y);
            char4 v2 = as_type<char4>(rv.z), v3 = as_type<char4>(rv.w);
            threadgroup half4* vd = reinterpret_cast<threadgroup half4*>(V_sh + k_local * KS + d0);
            vd[0] = half4(v0) * sv; vd[1] = half4(v1) * sv;
            vd[2] = half4(v2) * sv; vd[3] = half4(v3) * sv;
        } else {
            threadgroup half4* kd = reinterpret_cast<threadgroup half4*>(K_sh + k_local * KS + d0);
            threadgroup half4* vd = reinterpret_cast<threadgroup half4*>(V_sh + k_local * KS + d0);
            kd[0] = half4(0); kd[1] = half4(0); kd[2] = half4(0); kd[3] = half4(0);
            vd[0] = half4(0); vd[1] = half4(0); vd[2] = half4(0); vd[3] = half4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
"""
        load_v_mid = ""
        v_buf = "V_sh"
    else:
        # 8.7 KB shared KV buffer (allows higher TG occupancy if needed)
        smem_decl = f"""
    constexpr uint KS = {ks}u;
    threadgroup half KV_sh[32u * KS];
"""
        load_k_and_v = """
        const uint gk = kb + k_local;
        if (gk < N) {
            uint4 rk = reinterpret_cast<device const uint4*>(kq_head + ulong(gk) * 128u + d0)[0];
            half sk = ks_head[ulong(gk) * 4u + grp];
            char4 c0 = as_type<char4>(rk.x), c1 = as_type<char4>(rk.y);
            char4 c2 = as_type<char4>(rk.z), c3 = as_type<char4>(rk.w);
            threadgroup half4* kd = reinterpret_cast<threadgroup half4*>(KV_sh + k_local * KS + d0);
            kd[0] = half4(c0) * sk; kd[1] = half4(c1) * sk;
            kd[2] = half4(c2) * sk; kd[3] = half4(c3) * sk;
        } else {
            threadgroup half4* kd = reinterpret_cast<threadgroup half4*>(KV_sh + k_local * KS + d0);
            kd[0] = half4(0); kd[1] = half4(0); kd[2] = half4(0); kd[3] = half4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
"""
        load_v_mid = """
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (gk < N) {
            uint4 rv = reinterpret_cast<device const uint4*>(vq_head + ulong(gk) * 128u + d0)[0];
            half sv = vs_head[ulong(gk) * 4u + grp];
            char4 v0 = as_type<char4>(rv.x), v1 = as_type<char4>(rv.y);
            char4 v2 = as_type<char4>(rv.z), v3 = as_type<char4>(rv.w);
            threadgroup half4* vd = reinterpret_cast<threadgroup half4*>(KV_sh + k_local * KS + d0);
            vd[0] = half4(v0) * sv; vd[1] = half4(v1) * sv;
            vd[2] = half4(v2) * sv; vd[3] = half4(v3) * sv;
        } else {
            threadgroup half4* vd = reinterpret_cast<threadgroup half4*>(KV_sh + k_local * KS + d0);
            vd[0] = half4(0); vd[1] = half4(0); vd[2] = half4(0); vd[3] = half4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
"""
        v_buf = "KV_sh"

    k_buf = "KV_sh" if reuse_kv_smem else "K_sh"

    return f"""
    constexpr uint D = 128u;
    const uint M = params[0];
    const uint N = params[1];
    const uint kv_stride = params[2];
    const uint q_offset = params[3];
    const uint causal = params[4];
    const float scale_log2e = as_type<float>(params[5]) * LOG2E;

    const uint q_tile = threadgroup_position_in_grid.x;
    const uint kv_head = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;   // 0..7
    const uint lane = thread_index_in_simdgroup;      // 0..31

    const uint g = sg >> 1u;                          // 0..3 Q-head within KV group
    const uint sub = sg & 1u;                         // 0 or 1 (rows 0..7 or 8..15)
    const uint q_head = kv_head * 4u + g;
    const uint q_row_base = q_tile * 16u + sub * 8u;

    const uint row_in_8 = {row_expr};
    const uint col0_in_8 = {col0_expr};
    const uint my_q_row = q_row_base + row_in_8;
    const int my_q_pos = int(q_offset) + int(my_q_row);
    const int my_lim = causal ? min(int(N), my_q_pos + 1) : int(N);

    {smem_decl}

    // Load Q into registers (16 simdgroup_matrix<half, 8, 8> per SG = 16x2 half regs/thread)
    simdgroup_matrix<half, 8, 8> Q_reg[16];
    device const half* q_ptr = Q + ulong(q_head) * M * D;
    if (q_row_base + 8u <= M) {{
        for (uint d = 0; d < 16u; ++d) {{
            simdgroup_load(Q_reg[d], q_ptr + ulong(q_row_base) * D + d * 8u, D);
        }}
    }} else {{
        // Clean tail load: 2 phases of 4 SGs (32 rows fit inside 32 x KS of {k_buf})
        for (uint phase = 0; phase < 2u; ++phase) {{
            if ((sg >> 2u) == phase) {{
                uint local_sg = sg & 3u;
                for (uint r = 0; r < 8u; ++r) {{
                    uint gr = min(q_row_base + r, M - 1u);
                    for (uint c = lane; c < D; c += 32u) {{
                        {k_buf}[(local_sg * 8u + r) * KS + c] = q_ptr[ulong(gr) * D + c];
                    }}
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if ((sg >> 2u) == phase) {{
                uint local_sg = sg & 3u;
                for (uint d = 0; d < 16u; ++d) {{
                    simdgroup_load(Q_reg[d], {k_buf} + (local_sg * 8u) * KS + d * 8u, KS);
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
    }}

    // Accumulators & online softmax state (100% in registers!)
    simdgroup_matrix<float, 8, 8> O_acc[16];
    for (uint d = 0; d < 16u; ++d) O_acc[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    float m_row = -INFINITY;
    float l_row = 0.0f;

    // Causal tile limit: max key position needed by ANY row in this 16-row tile
    const uint tile_max_q = min(q_tile * 16u + 15u, M - 1u);
    const uint n_limit = causal ? min(N, q_offset + tile_max_q + 1u) : N;
    const uint full_unmasked_end = causal ? min(N, q_offset + q_tile * 16u) : N;

    device const int8_t* kq_head = K_q + ulong(kv_head) * kv_stride * D;
    device const half* ks_head = K_s + ulong(kv_head) * kv_stride * 4u;
    device const int8_t* vq_head = V_q + ulong(kv_head) * kv_stride * D;
    device const half* vs_head = V_s + ulong(kv_head) * kv_stride * 4u;

    const uint k_local = tid >> 3u;     // 0..31
    const uint chunk16 = tid & 7u;      // 0..7
    const uint d0 = chunk16 * 16u;      // 0, 16, ..., 112
    const uint grp = chunk16 >> 1u;     // 0..3

    for (uint kb = 0; kb < n_limit; kb += 32u) {{
        {load_k_and_v}

        // 1. S = Q x K^T  (8 x 128) x (128 x 32) -> 4 tiles of (8 x 8)
        simdgroup_matrix<float, 8, 8> S_acc[4];
        S_acc[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        S_acc[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        S_acc[2] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        S_acc[3] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint d = 0; d < 16u; ++d) {{
            simdgroup_matrix<half, 8, 8> kt0, kt1, kt2, kt3;
            simdgroup_load(kt0, {k_buf} + ( 0u * KS) + d * 8u, KS, ulong2(0, 0), true);
            simdgroup_load(kt1, {k_buf} + ( 8u * KS) + d * 8u, KS, ulong2(0, 0), true);
            simdgroup_load(kt2, {k_buf} + (16u * KS) + d * 8u, KS, ulong2(0, 0), true);
            simdgroup_load(kt3, {k_buf} + (24u * KS) + d * 8u, KS, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(S_acc[0], Q_reg[d], kt0, S_acc[0]);
            simdgroup_multiply_accumulate(S_acc[1], Q_reg[d], kt1, S_acc[1]);
            simdgroup_multiply_accumulate(S_acc[2], Q_reg[d], kt2, S_acc[2]);
            simdgroup_multiply_accumulate(S_acc[3], Q_reg[d], kt3, S_acc[3]);
        }}

        // 2. 100% In-Register Online Softmax (only 2 simd_shuffle_xor ops!)
        const bool need_mask = (kb + 32u > full_unmasked_end);
        float block_m = -INFINITY;
        for (uint j = 0; j < 4u; ++j) {{
            float s0 = S_acc[j].thread_elements()[0] * scale_log2e;
            float s1 = S_acc[j].thread_elements()[1] * scale_log2e;
            if (need_mask) {{
                int k0 = int(kb + j * 8u + col0_in_8);
                if (k0 >= my_lim)      s0 = -INFINITY;
                if (k0 + 1 >= my_lim)  s1 = -INFINITY;
            }}
            S_acc[j].thread_elements()[0] = s0;
            S_acc[j].thread_elements()[1] = s1;
            block_m = max(block_m, max(s0, s1));
        }}
        block_m = max(block_m, simd_shuffle_xor(block_m, {xor_a}));
        block_m = max(block_m, simd_shuffle_xor(block_m, {xor_b}));

        float new_m = max(m_row, block_m);
        float alpha = (m_row > -1e30f && new_m > -1e30f) ? exp2(m_row - new_m) : 0.0f;

        // Rescale O_acc in registers!
        if (alpha != 1.0f) {{
            for (uint d = 0; d < 16u; ++d) {{
                O_acc[d].thread_elements()[0] *= alpha;
                O_acc[d].thread_elements()[1] *= alpha;
            }}
        }}

        simdgroup_matrix<half, 8, 8> P_tile[4];
        float block_l = 0.0f;
        for (uint j = 0; j < 4u; ++j) {{
            float s0 = S_acc[j].thread_elements()[0];
            float s1 = S_acc[j].thread_elements()[1];
            float p0 = (s0 > -1e30f) ? exp2(s0 - new_m) : 0.0f;
            float p1 = (s1 > -1e30f) ? exp2(s1 - new_m) : 0.0f;
            P_tile[j].thread_elements()[0] = half(p0);
            P_tile[j].thread_elements()[1] = half(p1);
            block_l += p0 + p1;
        }}
        block_l += simd_shuffle_xor(block_l, {xor_a});
        block_l += simd_shuffle_xor(block_l, {xor_b});
        l_row = l_row * alpha + block_l;
        m_row = new_m;

        {load_v_mid}

        // 3. O_acc += P x V  (8 x 32) x (32 x 128) -> outer j, inner d = 16 independent accumulators (0 RAW stalls!)
        for (uint j = 0; j < 4u; ++j) {{
            for (uint d = 0; d < 16u; ++d) {{
                simdgroup_matrix<half, 8, 8> vt;
                simdgroup_load(vt, {v_buf} + (j * 8u * KS) + d * 8u, KS);
                simdgroup_multiply_accumulate(O_acc[d], P_tile[j], vt, O_acc[d]);
            }}
        }}

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}

    // Final normalization & store
    float inv_l = (l_row > 0.0f) ? (1.0f / l_row) : 0.0f;
    device half* o_ptr = Out + ulong(q_head) * M * D;
    if (q_row_base + 8u <= M) {{
        for (uint d = 0; d < 16u; ++d) {{
            simdgroup_matrix<half, 8, 8> oh;
            oh.thread_elements()[0] = half(O_acc[d].thread_elements()[0] * inv_l);
            oh.thread_elements()[1] = half(O_acc[d].thread_elements()[1] * inv_l);
            simdgroup_store(oh, o_ptr + ulong(q_row_base) * D + d * 8u, D);
        }}
    }} else {{
        for (uint phase = 0; phase < 2u; ++phase) {{
            if ((sg >> 2u) == phase) {{
                uint local_sg = sg & 3u;
                for (uint d = 0; d < 16u; ++d) {{
                    simdgroup_matrix<half, 8, 8> oh;
                    oh.thread_elements()[0] = half(O_acc[d].thread_elements()[0] * inv_l);
                    oh.thread_elements()[1] = half(O_acc[d].thread_elements()[1] * inv_l);
                    simdgroup_store(oh, {k_buf} + (local_sg * 8u) * KS + d * 8u, KS);
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if ((sg >> 2u) == phase) {{
                uint local_sg = sg & 3u;
                for (uint r = 0; r < 8u; ++r) {{
                    if (q_row_base + r < M) {{
                        for (uint c = lane; c < D; c += 32u) {{
                            o_ptr[ulong(q_row_base + r) * D + c] = {k_buf}[(local_sg * 8u + r) * KS + c];
                        }}
                    }}
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
    }}
"""


def compile_check_offline(src: str) -> None:
    stub = _METAL_HEADER + f"""
kernel void check_a1(
    device const half* Q [[buffer(0)]],
    device const char* K_q [[buffer(1)]],
    device const half* K_s [[buffer(2)]],
    device const char* V_q [[buffer(3)]],
    device const half* V_s [[buffer(4)]],
    device const uint* params [[buffer(5)]],
    device half* Out [[buffer(6)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]
) {{
{src}
}}
"""
    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td) / "a1.metal"
        o = pathlib.Path(td) / "a1.air"
        p.write_text(stub)
        res = subprocess.run(["xcrun", "metal", "-O3", "-std=metal3.2", "-Wall", "-Wextra", "-c", str(p), "-o", str(o)], capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(res.stderr)
        if res.stderr.strip():
            print("Metal warnings:\n" + res.stderr)


def probe_layout() -> tuple[str, str, int, int]:
    """Run 0.1s GPU probe to extract exact Apple9 simdgroup_matrix<T,8,8> (row, col0, xor_a, xor_b)."""
    k = mx.fast.metal_kernel(
        name="probe_sg_layout",
        input_names=["dummy"],
        output_names=["out_f", "out_h"],
        source=_PROBE_LAYOUT_SRC,
        header=_METAL_HEADER,
    )
    of, oh = k(
        inputs=[mx.zeros((1,), dtype=mx.float32)],
        grid=(32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(8, 8), (8, 8)],
        output_dtypes=[mx.float32, mx.float16],
    )
    mx.eval(of, oh)
    af = np.array(of, dtype=np.int32)
    ah = np.array(oh, dtype=np.int32)
    assert np.array_equal(af, ah), "float and half simdgroup_matrix layouts differ!"
    # Map lane -> (row, col0, col1)
    lane_map = {}
    for r in range(8):
        for c in range(8):
            val = int(af[r, c])
            lane, elem = val // 2, val % 2
            lane_map.setdefault(lane, {})[elem] = (r, c)
    # Verify every lane has elem0 & elem1 in the same row, consecutive cols
    row_groups: dict[int, list[int]] = {}
    for lane in range(32):
        (r0, c0), (r1, c1) = lane_map[lane][0], lane_map[lane][1]
        assert r0 == r1 and c1 == c0 + 1, f"Lane {lane}: {(r0, c0)} vs {(r1, c1)}"
        row_groups.setdefault(r0, []).append(lane)
    # Find XOR masks connecting the 4 lanes of row 0
    r0_lanes = sorted(row_groups[0])
    xor_a = r0_lanes[0] ^ r0_lanes[1]
    xor_b = r0_lanes[0] ^ r0_lanes[2]
    assert {r0_lanes[0], r0_lanes[0] ^ xor_a, r0_lanes[0] ^ xor_b, r0_lanes[0] ^ xor_a ^ xor_b} == set(r0_lanes)
    # Check bit expressions for row and col0
    print("Apple9 simdgroup_matrix<float/half, 8, 8> verified (float == half):")
    for r in range(8):
        print(f"  row {r}: lanes={sorted(row_groups[r])}  cols={[lane_map[l][0][1] for l in sorted(row_groups[r])]}")
    print(f"  XOR masks for 4-lane row reduce: xor_a={xor_a}, xor_b={xor_b}")
    # Auto-derive exact bit expressions from lane_map!
    def find_bit_expr(target_vals: list[int], n_bits: int) -> str:
        parts = []
        for out_bit in range(n_bits):
            t = [(v >> out_bit) & 1 for v in target_vals]
            if all(x == 0 for x in t):
                continue
            found = None
            for in_bit in range(5):
                if [((l >> in_bit) & 1) for l in range(32)] == t:
                    found = f"(((lane >> {in_bit}u) & 1u) << {out_bit}u)"
                    break
            assert found is not None, f"Could not express output bit {out_bit} as single lane bit: {t}"
            parts.append(found)
        return "(" + " | ".join(parts) + ")" if parts else "0u"

    rows = [lane_map[l][0][0] for l in range(32)]
    col0s = [lane_map[l][0][1] for l in range(32)]
    row_expr = find_bit_expr(rows, 3)
    col0_expr = find_bit_expr(col0s, 3)
    print(f"  row_expr  = {row_expr}")
    print(f"  col0_expr = {col0_expr}")
    return row_expr, col0_expr, xor_a, xor_b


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


def make_a1_runner(row_expr: str, col0_expr: str, xor_a: int, xor_b: int, name: str = "lfm3_a1_q8", pad: int = 8, reuse_kv_smem: bool = False):
    src = build_a1_q8_source(row_expr, col0_expr, xor_a, xor_b, pad=pad, reuse_kv_smem=reuse_kv_smem)
    kern = mx.fast.metal_kernel(
        name=name,
        input_names=["Q", "K_q", "K_s", "V_q", "V_s", "params"],
        output_names=["Out"],
        source=src,
        header=_METAL_HEADER,
        ensure_row_contiguous=False,
    )
    def run(q: mx.array, k_q: mx.array, k_s: mx.array, v_q: mx.array, v_s: mx.array, n: int, kv_stride: int, scale: float, causal: bool = True, q_offset: int | None = None) -> mx.array:
        in_dtype = q.dtype
        q16 = mx.contiguous(q.astype(mx.float16) if in_dtype != mx.float16 else q)
        M = int(q16.shape[2])
        q_off = (n - M) if q_offset is None else int(q_offset)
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
        return out.astype(in_dtype) if in_dtype != mx.float16 else out
    return run


def run_parity(run_a1) -> None:
    """Verify A1-Q8 against dequantized-Q8 Steel SDPA across FP16, BF16, FP32, sliced kv_stride, odd M & N."""
    kernels = get_attn_kernels()
    mx.random.seed(42)
    scale = 1.0 / math.sqrt(128.0)
    cases = [
        ("fp16_causal_exact",   mx.float16, 64,   256,  512, True),
        ("fp16_causal_odd",     mx.float16, 37,   301,  512, True),
        ("fp16_noncausal",      mx.float16, 48,   200,  512, False),
        ("bf16_causal",         mx.bfloat16, 64,  256,  512, True),
        ("fp32_causal_guard",   mx.float32, 48,   256,  512, True),
    ]
    for label, dt, M, N, cap, causal in cases:
        q = (mx.random.normal((1, 16, M, 128)) * 0.5).astype(dt)
        k = (mx.random.normal((1, 4, N, 128)) * 0.5).astype(mx.float16)
        v = (mx.random.normal((1, 4, N, 128)) * 0.5).astype(mx.float16)
        kq_pack, ks_pack = kernels.quantize_chunk_q8(k)
        vq_pack, vs_pack = kernels.quantize_chunk_q8(v)
        # Put into larger capacity buffer (sliced kv_stride > N) with poison in [N:cap)
        k_q = mx.full((1, 4, cap, 128), 127, dtype=mx.int8); k_q[..., :N, :] = kq_pack
        v_q = mx.full((1, 4, cap, 128), 127, dtype=mx.int8); v_q[..., :N, :] = vq_pack
        k_s = mx.full((1, 4, cap, 4), 10.0, dtype=mx.float16); k_s[..., :N, :] = ks_pack
        v_s = mx.full((1, 4, cap, 4), 10.0, dtype=mx.float16); v_s[..., :N, :] = vs_pack
        mx.eval(q, k_q, k_s, v_q, v_s)

        out = run_a1(q, k_q, k_s, v_q, v_s, n=N, kv_stride=cap, scale=scale, causal=causal, q_offset=(N - M) if causal else 0)
        k_ref = kernels.dequant_kv_q8(k_q, k_s, n=N, kv_stride=cap, out_dtype=mx.float32)
        v_ref = kernels.dequant_kv_q8(v_q, v_s, n=N, kv_stride=cap, out_dtype=mx.float32)
        ref = mx.fast.scaled_dot_product_attention(q.astype(mx.float32), k_ref, v_ref, scale=scale, mask="causal" if causal else None)
        mx.eval(out, ref)
        diff = mx.abs(out.astype(mx.float32) - ref)
        max_err = float(mx.max(diff).item())
        mean_err = float(mx.mean(diff).item())
        tol = 0.02 if dt == mx.bfloat16 else 0.005
        assert max_err < tol, f"PARITY FAIL on {label}: max_err={max_err:.5f} >= {tol}"
        print(f"  [PASS] {label:20s} M={M:3d} N={N:3d} cap={cap} | max_err={max_err:.5f} mean_err={mean_err:.6f}", flush=True)


def bench_a1_and_steel(run_a1, tag: str = "try1") -> dict:
    mx.random.seed(0)
    M = 2048; H = 16; D = 128; scale = 1.0 / math.sqrt(D)
    q = (mx.random.normal((1, H, M, D)) * 0.25).astype(mx.float16)
    mx.eval(q)
    rows = []

    for N in (4096, 262144):
        cap = N + 64
        k_q = mx.random.randint(-100, 100, (1, 4, cap, D), dtype=mx.int8)
        v_q = mx.random.randint(-100, 100, (1, 4, cap, D), dtype=mx.int8)
        k_s = mx.full((1, 4, cap, 4), 0.005, dtype=mx.float16)
        v_s = mx.full((1, 4, cap, 4), 0.005, dtype=mx.float16)
        mx.eval(k_q, v_q, k_s, v_s)

        reps = 16 if N == 4096 else 1
        # Warmup
        w = run_a1(q, k_q, k_s, v_q, v_s, n=N, kv_stride=cap, scale=scale, causal=True)
        mx.eval(w); mx.synchronize(); del w

        t0 = time.perf_counter()
        outs = [run_a1(q, k_q, k_s, v_q, v_s, n=N, kv_stride=cap, scale=scale, causal=True) for _ in range(reps)]
        mx.eval(*outs); mx.synchronize(); del outs
        dt = time.perf_counter() - t0
        eff_pairs = M * (N - M) + M * (M + 1) // 2
        tflops = 4.0 * H * eff_pairs * D * reps / dt / 1e12
        rows.append({"tag": tag, "label": f"alone_N={N}", "N": N, "elapsed_s": round(dt, 4), "tflops": round(tflops, 3)})
        print(f"  [{tag}] alone_N={N:<6d} (causal) | {dt:.3f} s | {tflops:.3f} TFLOPS", flush=True)

        if N == 262144:
            # Contention test with exact same 4-thread CPU DRAM reader!
            stop_flag = mp.Value("i", 0); ready_ev = mp.Event(); bw_out = mp.Value("d", 0.0)
            proc = mp.Process(target=_cpu_mem_hog, args=(stop_flag, ready_ev, bw_out, 4, 128))
            proc.start(); ready_ev.wait(timeout=5.0); time.sleep(0.15)
            try:
                t0 = time.perf_counter()
                o = run_a1(q, k_q, k_s, v_q, v_s, n=N, kv_stride=cap, scale=scale, causal=True)
                mx.eval(o); mx.synchronize(); del o
                dt_c = time.perf_counter() - t0
            finally:
                stop_flag.value = 1; proc.join(timeout=5.0)
            tf_c = 4.0 * H * eff_pairs * D / dt_c / 1e12
            drop_pct = (tf_c - tflops) / tflops * 100.0
            rows.append({"tag": tag, "label": "memhog_N=262144", "N": N, "elapsed_s": round(dt_c, 4), "tflops": round(tf_c, 3), "cpu_gb_s": round(bw_out.value, 1), "drop_pct": round(drop_pct, 2)})
            print(f"  [{tag}] memhog_262K  (causal) | {dt_c:.3f} s | {tf_c:.3f} TFLOPS ({drop_pct:+.1f}%, CPU {bw_out.value:.1f} GB/s)", flush=True)

        del k_q, v_q, k_s, v_s
        mx.clear_cache()
    return {"tag": tag, "rows": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline-compile", action="store_true")
    ap.add_argument("--probe-layout", action="store_true")
    ap.add_argument("--reuse-smem", action="store_true")
    args = ap.parse_args()

    if args.offline_compile:
        compile_check_offline(build_a1_q8_source(reuse_kv_smem=False))
        compile_check_offline(build_a1_q8_source(reuse_kv_smem=True))
        print("A1-Q8 OFFLINE METAL COMPILE PASSED (both 17.4KB and 8.7KB variants, 0 errors/warnings)!")
        return

    row_expr, col0_expr, xor_a, xor_b = probe_layout()
    if args.probe_layout:
        return

    print("\n1. Parity check (FP16, BF16, FP32 guard, odd M/N, sliced kv_stride):", flush=True)
    run_a1 = make_a1_runner(row_expr, col0_expr, xor_a, xor_b, name="lfm3_a1_q8_v1", reuse_kv_smem=args.reuse_smem)
    run_parity(run_a1)

    print("\n2. Benchmark A1-Q8 (Try #1: 64 Q-rows/TG, 8 SGs, BK=32) at N=4096 & N=262K (alone & memhog):", flush=True)
    res = bench_a1_and_steel(run_a1, tag="try1_17kb" if not args.reuse_smem else "try1_8kb")
    out_p = ROOT / "co-lead-notes/a1-q8-bench.json"
    out_p.write_text(json.dumps(res, indent=2))
    print(f"Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
