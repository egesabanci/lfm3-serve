#!/usr/bin/env python3
"""MLX 0.32.5 Attention Micro-Benchmark Harness for LFM3-1.7B on Apple M3.

Benchmarks `mx.fast.scaled_dot_product_attention` AND custom `KernelA` on exact LFM3
global-attention geometry: Hq = 16, Hkv = 4 (4:1 GQA), head_dim = 128, bf16 and fp16,
with synthetic K and V filled to N = 8K, 32K, 64K, 128K, 262K.

Two regimes:
  - Prompt (chunked prefill): M = 512, 1024, 2048, 4096 tail-aligned causal queries
  - Writing (decode + speculative verify): M = 1, 2, 4, 6, 8 tail-aligned causal queries

Reports achieved TFLOPS (% of measured 3.31 TF M3 peak) and GB/s (% of measured 91.1 GB/s).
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
from typing import Any, Callable

import mlx.core as mx

from kernel_a import KernelA

# Measured sustained Apple M3 hardware ceilings (probes/roofline/, commit 28564c0)
PEAK_TFLOPS = 3.31
PEAK_GBPS = 91.1

HQ = 16
HKV = 4
HEAD_DIM = 128
NUM_GLOBAL_LAYERS = 6
FULL_CTX = 262144


def get_swap_usage() -> str:
    try:
        return subprocess.check_output(["sysctl", "vm.swapusage"], text=True, timeout=5).strip()
    except Exception as exc:
        return f"unavailable ({exc})"


def causal_attn_flops(m: int, n: int) -> float:
    """Exact QK^T + PV FLOPs for M tail-aligned causal queries against N KV tokens."""
    pairs = float(m) * float(n) - float(m) * float(m - 1) / 2.0
    return float(HQ) * pairs * (4.0 * HEAD_DIM)


def min_attn_bytes(m: int, n: int, elem_bytes: int = 2) -> float:
    """Minimum DRAM bytes: read K & V once per KV head + read Q + write O."""
    kv_bytes = 2.0 * HKV * n * HEAD_DIM * elem_bytes
    qo_bytes = 2.0 * HQ * m * HEAD_DIM * elem_bytes
    return kv_bytes + qo_bytes


def time_op(fn: Callable[[], mx.array], min_sec: float = 0.6, min_iters: int = 3, max_iters: int = 200) -> tuple[float, int]:
    """Warmup, calibrate, and sustain MLX GPU execution for >= min_sec."""
    # Warmup 2 runs
    for _ in range(2):
        y = fn()
        mx.eval(y)
    mx.synchronize()

    # Calibrate 1 run
    t0 = time.perf_counter()
    y = fn()
    mx.eval(y)
    mx.synchronize()
    one_s = max(time.perf_counter() - t0, 1e-6)

    iters = max(min_iters, min(max_iters, int(math.ceil(min_sec / one_s))))

    # Sustained batch (keep chain alive via lightweight eval per batch or small unrolled queue)
    t0 = time.perf_counter()
    outs = []
    for _ in range(iters):
        outs.append(fn())
    mx.eval(*outs)
    mx.synchronize()
    total_s = time.perf_counter() - t0
    return total_s / iters, iters


def run_parity_checks(kernel_a: KernelA, dtypes: list[str]) -> list[dict[str, Any]]:
    """Verify KernelA numerical parity vs MLX SDPA on prompt, verify, and decode shapes."""
    scale = 1.0 / math.sqrt(HEAD_DIM)
    results = []
    cases = [
        (8192, 1),
        (8192, 2),
        (8192, 6),
        (8192, 8),
        (8192, 512),
        (32768, 1),
        (32768, 6),
        (32768, 512),
    ]
    mx.random.seed(42)
    for dname in dtypes:
        dtype = mx.bfloat16 if dname == "bf16" else mx.float16
        for n, m in cases:
            q = (mx.random.normal((1, HQ, m, HEAD_DIM)) * 0.5).astype(dtype)
            k = (mx.random.normal((1, HKV, n, HEAD_DIM)) * 0.5).astype(dtype)
            v = (mx.random.normal((1, HKV, n, HEAD_DIM)) * 0.5).astype(dtype)
            mx.eval(q, k, v)

            ref = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask="causal")
            got = kernel_a(q, k, v, scale=scale, causal=True)
            mx.eval(ref, got)

            diff = mx.abs(ref.astype(mx.float32) - got.astype(mx.float32))
            max_err = float(diff.max().item())
            mean_err = float(diff.mean().item())
            ref_n = ref.astype(mx.float32).reshape(-1, HEAD_DIM)
            got_n = got.astype(mx.float32).reshape(-1, HEAD_DIM)
            cos = float((mx.sum(ref_n * got_n, axis=-1) / (mx.linalg.norm(ref_n, axis=-1) * mx.linalg.norm(got_n, axis=-1) + 1e-8)).mean().item())
            tol = 2.5e-2 if dname == "bf16" else 5.0e-3
            ok = (max_err < tol) and (cos > 0.9995)
            results.append({
                "dtype": dname, "N": n, "M": m,
                "max_err": round(max_err, 6), "mean_err": round(mean_err, 6),
                "cos": round(cos, 6), "ok": ok,
            })
            print(f"[PARITY] {dname:4s} N={n:6d} M={m:4d} | max_err={max_err:.5f} mean_err={mean_err:.6f} cos={cos:.6f} | {'OK' if ok else 'FAIL'}", flush=True)
            del q, k, v, ref, got
        mx.clear_cache()
    return results


def bench_suite(
    backend_name: str,
    attn_fn: Callable[[mx.array, mx.array, mx.array, float], mx.array],
    dtypes: list[str],
    lengths: list[int],
    prompt_ms: list[int],
    write_ms: list[int],
    min_sec: float,
) -> list[dict[str, Any]]:
    scale = 1.0 / math.sqrt(HEAD_DIM)
    rows: list[dict[str, Any]] = []
    mx.random.seed(123)

    for dname in dtypes:
        dtype = mx.bfloat16 if dname == "bf16" else mx.float16
        for n in lengths:
            # Allocate synthetic KV cache once per (dtype, N)
            k = (mx.random.normal((1, HKV, n, HEAD_DIM)) * 0.25).astype(dtype)
            v = (mx.random.normal((1, HKV, n, HEAD_DIM)) * 0.25).astype(dtype)
            mx.eval(k, v)
            mx.synchronize()

            # 1. Prompt (chunked prefill) cases
            if prompt_ms:
                print(f"\n[{backend_name}] PROMPT {dname} N={n} (KV={2*HKV*n*HEAD_DIM*2/1e6:.1f} MB/layer)", flush=True)
                print(f"{'M':>6s} | {'ms':>9s} | {'TFLOPS':>7s} | {'%3.31TF':>7s} | {'GB/s':>7s} | {'%91.1':>6s} | {'Iters':>5s}", flush=True)
                for m in prompt_ms:
                    if m > n:
                        continue
                    q = (mx.random.normal((1, HQ, m, HEAD_DIM)) * 0.25).astype(dtype)
                    mx.eval(q)
                    sec, iters = time_op(lambda: attn_fn(q, k, v, scale), min_sec=min_sec, min_iters=2, max_iters=60)
                    flops = causal_attn_flops(m, n)
                    bmin = min_attn_bytes(m, n, 2)
                    tf = flops / sec / 1e12
                    gbps = bmin / sec / 1e9
                    rows.append({
                        "backend": backend_name, "mode": "prompt", "dtype": dname, "N": n, "M": m,
                        "ms": round(sec * 1e3, 3), "tflops": round(tf, 3),
                        "pct_peak_tf": round(100.0 * tf / PEAK_TFLOPS, 1),
                        "gbps": round(gbps, 2), "pct_peak_gbps": round(100.0 * gbps / PEAK_GBPS, 1),
                        "iters": iters,
                    })
                    print(
                        f"{m:6d} | {sec*1e3:9.2f} | {tf:7.3f} | {100*tf/PEAK_TFLOPS:6.1f}% | "
                        f"{gbps:7.2f} | {100*gbps/PEAK_GBPS:5.1f}% | {iters:5d}",
                        flush=True,
                    )
                    del q

            # 2. Writing (decode + verify) cases
            if write_ms:
                print(f"\n[{backend_name}] WRITE  {dname} N={n}", flush=True)
                print(f"{'M':>6s} | {'ms':>9s} | {'v=T/T1':>6s} | {'GB/s':>7s} | {'%91.1':>6s} | {'TFLOPS':>7s} | {'%3.31TF':>7s} | {'6L ms':>7s}", flush=True)
                t1_sec = None
                for m in write_ms:
                    if m > n:
                        continue
                    q = (mx.random.normal((1, HQ, m, HEAD_DIM)) * 0.25).astype(dtype)
                    mx.eval(q)
                    sec, iters = time_op(lambda: attn_fn(q, k, v, scale), min_sec=min_sec, min_iters=5, max_iters=300)
                    if m == 1:
                        t1_sec = sec
                    v_ratio = (sec / t1_sec) if (t1_sec is not None) else 1.0
                    flops = causal_attn_flops(m, n)
                    bmin = min_attn_bytes(m, n, 2)
                    tf = flops / sec / 1e12
                    gbps = bmin / sec / 1e9
                    rows.append({
                        "backend": backend_name, "mode": "write", "dtype": dname, "N": n, "M": m,
                        "ms": round(sec * 1e3, 3), "v_ratio": round(v_ratio, 3),
                        "gbps": round(gbps, 2), "pct_peak_gbps": round(100.0 * gbps / PEAK_GBPS, 1),
                        "tflops": round(tf, 3), "pct_peak_tf": round(100.0 * tf / PEAK_TFLOPS, 1),
                        "six_layer_ms": round(sec * 1e3 * NUM_GLOBAL_LAYERS, 2), "iters": iters,
                    })
                    print(
                        f"{m:6d} | {sec*1e3:9.3f} | {v_ratio:6.2f} | {gbps:7.2f} | {100*gbps/PEAK_GBPS:5.1f}% | "
                        f"{tf:7.3f} | {100*tf/PEAK_TFLOPS:6.1f}% | {sec*1e3*NUM_GLOBAL_LAYERS:7.2f}",
                        flush=True,
                    )
                    del q

            del k, v
            gc.collect()
            mx.clear_cache()

    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="MLX SDPA vs Kernel A micro-benchmark for LFM3-1.7B on M3")
    ap.add_argument("--backend", choices=["mlx", "kernel_a", "both"], default="mlx")
    ap.add_argument("--dtypes", nargs="+", choices=["bf16", "fp16"], default=["bf16", "fp16"])
    ap.add_argument("--lengths", type=int, nargs="+", default=[8192, 32768, 65536, 131072, 262144])
    ap.add_argument("--prompt-ms", type=int, nargs="*", default=[512, 1024, 2048, 4096])
    ap.add_argument("--write-ms", type=int, nargs="*", default=[1, 2, 4, 6, 8])
    ap.add_argument("--mode", choices=["all", "prompt", "write"], default="all")
    ap.add_argument("--min-sec", type=float, default=0.5, help="Sustained window per point (seconds)")
    ap.add_argument("--parity", action="store_true", help="Run KernelA vs MLX SDPA parity check first")
    ap.add_argument("--out", type=str, default="co-lead-notes/attn-bench-mlx.json")
    args = ap.parse_args()

    prompt_ms = args.prompt_ms if args.mode in ("all", "prompt") else []
    write_ms = args.write_ms if args.mode in ("all", "write") else []

    swap_before = get_swap_usage()
    print(f"MLX {mx.__version__} | device={mx.default_device()} | {swap_before}", flush=True)
    print(f"Ceilings: {PEAK_TFLOPS:.2f} TFLOPS compute, {PEAK_GBPS:.1f} GB/s read bandwidth", flush=True)

    kernel_a = KernelA() if (args.backend in ("kernel_a", "both") or args.parity) else None
    parity_rows = run_parity_checks(kernel_a, args.dtypes) if args.parity else []

    all_rows: list[dict[str, Any]] = []
    if args.backend in ("mlx", "both"):
        all_rows.extend(
            bench_suite(
                "mlx_sdpa",
                lambda q, k, v, sc: mx.fast.scaled_dot_product_attention(q, k, v, scale=sc, mask="causal"),
                args.dtypes, args.lengths, prompt_ms, write_ms, args.min_sec,
            )
        )
    if args.backend in ("kernel_a", "both"):
        assert kernel_a is not None
        all_rows.extend(
            bench_suite(
                "kernel_a",
                lambda q, k, v, sc: kernel_a(q, k, v, scale=sc, causal=True),
                args.dtypes, args.lengths, prompt_ms, write_ms, args.min_sec,
            )
        )

    swap_after = get_swap_usage()
    report = {
        "mlx_version": mx.__version__,
        "peak_tflops": PEAK_TFLOPS,
        "peak_gbps": PEAK_GBPS,
        "swap_before": swap_before,
        "swap_after": swap_after,
        "parity": parity_rows,
        "results": all_rows,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(f"\nSaved {args.out} | {swap_after}", flush=True)


if __name__ == "__main__":
    main()
