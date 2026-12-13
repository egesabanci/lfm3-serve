#!/usr/bin/env python3
"""Fast (<10s GPU) Kernel A v2 benchmark & parity harness:
  - Capacity-strided zero-copy KV cache (capacity=262144, active N=32768 & 262144)
  - Dual-tile vectorized A3 v2 (M=8 speculative verify)
  - Fused 8-bit KV cache (A2-Q8 M=1 decode & A3-Q8 M=8 verify)

DO NOT run while another lead holds the GPU in co-lead-notes/STATUS.md.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import subprocess
import time
from pathlib import Path

import mlx.core as mx

from kernel_a import KernelA

PEAK_TFLOPS = 3.31
PEAK_GBPS = 91.1
HQ, HKV, D = 16, 4, 128
CAPACITY = 262144


def swap_str() -> str:
    return subprocess.check_output(["sysctl", "vm.swapusage"], text=True, timeout=5).strip()


def bench_one(fn, warmup: int = 2, iters: int = 8) -> float:
    for _ in range(warmup):
        y = fn()
        mx.eval(y)
    mx.synchronize()
    t0 = time.perf_counter()
    outs = [fn() for _ in range(iters)]
    mx.eval(*outs)
    mx.synchronize()
    return (time.perf_counter() - t0) / iters


def run_parity(ka: KernelA, dtype) -> None:
    scale = 1.0 / math.sqrt(D)
    mx.random.seed(7)
    cap, active_n = 16384, 8192  # capacity != active_n tests kv_stride explicitly!
    k_full = (mx.random.normal((1, HKV, cap, D)) * 0.5).astype(dtype)
    v_full = (mx.random.normal((1, HKV, cap, D)) * 0.5).astype(dtype)
    mx.eval(k_full, v_full)

    k_q, k_s = ka.quantize_kv_q8(k_full, n=active_n, kv_stride=cap)
    v_q, v_s = ka.quantize_kv_q8(v_full, n=active_n, kv_stride=cap)
    mx.eval(k_q, k_s, v_q, v_s)

    for m in (1, 6, 8):
        q = (mx.random.normal((1, HQ, m, D)) * 0.5).astype(dtype)
        mx.eval(q)
        ref = mx.fast.scaled_dot_product_attention(q, k_full[:, :, :active_n, :], v_full[:, :, :active_n, :], scale=scale, mask="causal")
        got_bf = ka(q, k_full, v_full, scale=scale, n=active_n, kv_stride=cap)
        got_q8 = ka.call_q8(q, k_q, k_s, v_q, v_s, scale=scale, n=active_n, kv_stride=cap)
        mx.eval(ref, got_bf, got_q8)

        def metrics(a, b):
            af, bf = a.astype(mx.float32).reshape(-1, D), b.astype(mx.float32).reshape(-1, D)
            max_e = float(mx.abs(af - bf).max().item())
            rel_l2 = float((mx.linalg.norm(af - bf, axis=-1) / (mx.linalg.norm(af, axis=-1) + 1e-8)).mean().item())
            cos = float((mx.sum(af * bf, axis=-1) / (mx.linalg.norm(af, axis=-1) * mx.linalg.norm(bf, axis=-1) + 1e-8)).mean().item())
            return max_e, rel_l2, cos

        me_b, l2_b, c_b = metrics(ref, got_bf)
        me_q, l2_q, c_q = metrics(ref, got_q8)
        assert me_b < 5e-3 and c_b > 0.9999, f"16b parity failed M={m}: {me_b}, {c_b}"
        assert l2_q < 0.02 and c_q > 0.999, f"Q8 parity failed M={m}: {l2_q}, {c_q}"
        print(
            f"[PARITY {dtype} cap={cap} N={active_n} M={m}] "
            f"16b: max={me_b:.5f} l2={l2_b:.5f} cos={c_b:.6f} OK | "
            f"Q8: max={me_q:.5f} l2={l2_q:.5f} cos={c_q:.6f} OK",
            flush=True,
        )
    del k_full, v_full, k_q, k_s, v_q, v_s
    gc.collect()
    mx.clear_cache()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtype", choices=["fp16", "bf16"], default="fp16")
    ap.add_argument("--out", default="co-lead-notes/attn-bench-v2-fp16.json")
    args = ap.parse_args()

    dtype = mx.float16 if args.dtype == "fp16" else mx.bfloat16
    t_all = time.perf_counter()
    sw0 = swap_str()
    print(f"MLX {mx.__version__} | dtype={args.dtype} | {sw0}", flush=True)
    ka = KernelA()

    # 1. Parity with non-contiguous stride (cap=16384, active N=8192)
    run_parity(ka, dtype)

    # 2. Allocate ONE full-capacity 262,144 KV buffer (16b + Q8) and benchmark at N=32768 (sliced!) and N=262144
    scale = 1.0 / math.sqrt(D)
    mx.random.seed(99)
    k_bf = (mx.random.normal((1, HKV, CAPACITY, D)) * 0.25).astype(dtype)
    v_bf = (mx.random.normal((1, HKV, CAPACITY, D)) * 0.25).astype(dtype)
    mx.eval(k_bf, v_bf)
    k_q8, k_s = ka.quantize_kv_q8(k_bf, n=CAPACITY, kv_stride=CAPACITY)
    v_q8, v_s = ka.quantize_kv_q8(v_bf, n=CAPACITY, kv_stride=CAPACITY)
    mx.eval(k_q8, k_s, v_q8, v_s)
    mx.synchronize()

    # Time quantize_kv_q8 on 2048 tokens (1 chunk)
    q_chk_in = (mx.random.normal((1, HKV, 2048, D)) * 0.25).astype(dtype)
    mx.eval(q_chk_in)
    t_quant_2k = bench_one(lambda: ka.quantize_kv_q8(q_chk_in, n=2048, kv_stride=2048)[0], warmup=2, iters=10)
    print(f"\n[quantize_kv_q8] 2048 tokens (1 layer): {t_quant_2k*1e3:.3f} ms ({2048*4*128*3/t_quant_2k/1e9:.1f} GB/s)", flush=True)
    del q_chk_in

    rows = []
    for active_n in (32768, 262144):
        iters = 16 if active_n == 32768 else 6
        bf_bytes = 2.0 * HKV * active_n * D * 2.0
        q8_bytes = 2.0 * HKV * active_n * (D * 1.0 + 4.0 * 2.0)  # 136 B/tok/KV-head
        print(f"\n=== Active N = {active_n} (backing capacity = {CAPACITY}, {args.dtype}={bf_bytes/1e6:.1f} MB, Q8={q8_bytes/1e6:.1f} MB) ===", flush=True)
        print(f"{'Kernel':22s} | {'M':>2s} | {'ms/L':>7s} | {'6L ms':>7s} | {'GB/s':>7s} | {'%91.1':>6s} | {'TFLOPS':>6s}", flush=True)
        print("-" * 74, flush=True)

        for m in (1, 8):
            q = (mx.random.normal((1, HQ, m, D)) * 0.25).astype(dtype)
            mx.eval(q)
            flops = float(HQ) * (float(m) * active_n - m * (m - 1) / 2.0) * (4.0 * D)

            k_slice = k_bf[:, :, :active_n, :]
            v_slice = v_bf[:, :, :active_n, :]

            cases = [
                ("mlx_sdpa (sliced)", bf_bytes, lambda: mx.fast.scaled_dot_product_attention(q, k_slice, v_slice, scale=scale, mask="causal")),
                (f"kernel_a_v2 {args.dtype}", bf_bytes, lambda: ka(q, k_bf, v_bf, scale=scale, n=active_n, kv_stride=CAPACITY)),
                ("kernel_a_v2 Q8",   q8_bytes, lambda: ka.call_q8(q, k_q8, k_s, v_q8, v_s, scale=scale, n=active_n, kv_stride=CAPACITY)),
            ]
            for name, b_min, fn in cases:
                sec = bench_one(fn, warmup=2, iters=iters)
                gbps = b_min / sec / 1e9
                tf = flops / sec / 1e12
                rows.append({
                    "N": active_n, "capacity": CAPACITY, "M": m, "kernel": name,
                    "ms": round(sec * 1e3, 3), "six_layer_ms": round(sec * 1e3 * 6, 2),
                    "gbps": round(gbps, 2), "pct_gbps": round(100.0 * gbps / PEAK_GBPS, 1),
                    "tflops": round(tf, 3),
                })
                print(
                    f"{name:22s} | {m:2d} | {sec*1e3:7.3f} | {sec*1e3*6:7.2f} | {gbps:7.2f} | {100*gbps/PEAK_GBPS:5.1f}% | {tf:6.3f}",
                    flush=True,
                )
            del q

    sw1 = swap_str()
    elapsed = time.perf_counter() - t_all
    Path(args.out).write_text(json.dumps({
        "elapsed_sec": round(elapsed, 2), "swap_before": sw0, "swap_after": sw1,
        "quantize_2k_ms": round(t_quant_2k * 1e3, 3), "rows": rows,
    }, indent=2))
    print(f"\nDone in {elapsed:.1f}s | saved {args.out} | {sw1}", flush=True)


if __name__ == "__main__":
    main()
