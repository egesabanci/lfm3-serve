#!/usr/bin/env python3
"""Test whether MLX Steel SDPA (M=2048, 16Q:4KV, D=128, FP16) is DRAM-bandwidth-bound on M3.

Runs constant-FLOP (4.398 TFLOP = 1 call at N=262,144) sweeps across:
  N = 512, 1024, 4096, 32768, 262144  (reusing the SAME K, V buffer so small N stays cache-hot!)
plus memory-contention runs with a pure-CPU multi-threaded DRAM reader subprocess (0% GPU usage,
pure unified-memory bandwidth load) at N=1024 (cache-hot control) and N=262144 (DRAM target).

Run via: co-lead-notes/gpu.sh "Neon, steel bw test (<12s)" -- .venv-mlx/bin/python probes/attn_bench/bench_steel_bw.py
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import pathlib
import subprocess
import sys
import time

import mlx.core as mx
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]


def _cpu_mem_hog(stop_flag, ready_ev, bw_out, n_threads: int = 4, mb_per_thread: int = 128) -> None:
    """Pure-CPU multi-threaded DRAM reader (no GPU!) to create clean unified-memory bus contention."""
    import concurrent.futures

    bufs = [np.ones((mb_per_thread * 1024 * 1024 // 8,), dtype=np.float64) for _ in range(n_threads)]

    def worker(buf):
        total_bytes = 0
        t0 = time.perf_counter()
        acc = 0.0
        while not stop_flag.value:
            # np.sum streams linearly through DRAM at full CPU bandwidth (~15-20 GB/s per P-core)
            acc += float(buf.sum())
            total_bytes += buf.nbytes
        dt = max(time.perf_counter() - t0, 1e-6)
        return total_bytes / dt / 1e9, acc

    ready_ev.set()
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_threads) as ex:
        futs = [ex.submit(worker, b) for b in bufs]
        res = [f.result() for f in futs]
    bw_out.value = sum(r[0] for r in res)


def bench_point(q: mx.array, N: int, total_n: int = 262144, mask=None, label: str = "") -> dict:
    """Run exact `total_n / N` calls of SDPA(M=2048, N) on the SAME (1,4,N,128) K,V buffer."""
    M = int(q.shape[2])
    H = int(q.shape[1])
    D = int(q.shape[3])
    scale = 1.0 / math.sqrt(D)
    repeats = total_n // N
    assert repeats * N == total_n

    k = (mx.random.normal((1, 4, N, D)) * 0.25).astype(mx.float16)
    v = (mx.random.normal((1, 4, N, D)) * 0.25).astype(mx.float16)
    mx.eval(k, v)
    mx.synchronize()

    # Warm up Metal pipeline only once for tiny N (skip 1.6s warmup on N=262144!)
    if N <= 4096:
        w = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)
        mx.eval(w)
        mx.synchronize()
        del w

    # Queue `repeats` calls in batches of at most 8 (67 MB temp outputs, zero extra add ops!)
    t0 = time.perf_counter()
    done = 0
    while done < repeats:
        batch = min(8, repeats - done)
        outs = [mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask) for _ in range(batch)]
        mx.eval(*outs)
        del outs
        done += batch
    mx.synchronize()
    dt = time.perf_counter() - t0

    # Exact FLOPs: 4 * H * M * N * D per call (2*M*N*D for QK^T + 2*M*N*D for PV); causal reduces only last M of N
    if mask == "causal":
        eff_pairs = M * (N - M) + M * (M + 1) // 2
    else:
        eff_pairs = M * N
    flops = 4.0 * H * eff_pairs * D * repeats
    tflops = flops / dt / 1e12
    kv_mb = 2 * 4 * N * D * 2 / 1e6  # K + V FP16 MB

    del k, v
    mx.clear_cache()
    row = {
        "label": label or f"N={N}",
        "N": N,
        "repeats": repeats,
        "kv_mb": round(kv_mb, 2),
        "mask": str(mask),
        "elapsed_s": round(dt, 4),
        "tflops": round(tflops, 3),
    }
    print(f"  {row['label']:22s} | N={N:>6d} x{repeats:<3d} | KV={kv_mb:>6.1f} MB | {dt:.3f} s | {tflops:.3f} TFLOPS", flush=True)
    return row


def main() -> None:
    t_all = time.perf_counter()
    mx.random.seed(0)
    q = (mx.random.normal((1, 16, 2048, 128)) * 0.25).astype(mx.float16)
    mx.eval(q)

    print("1. Constant-FLOP (4.398 TFLOP) Steel SDPA length sweep (M=2048, 16Q:4KV, D=128, FP16, mask=None):", flush=True)
    rows = []
    for N in (512, 1024, 4096, 32768, 262144):
        rows.append(bench_point(q, N, total_n=262144, mask=None, label=f"alone_N={N}"))

    print("\n2. Causal mask check at N=262144 (exact prefill kernel check):", flush=True)
    rows.append(bench_point(q, 262144, total_n=262144, mask="causal", label="alone_causal_262K"))

    print("\n3. Memory-contention test (4-thread CPU DRAM reader, 0% GPU) at N=1024 (control) & N=262144:", flush=True)
    stop_flag = mp.Value("i", 0)
    ready_ev = mp.Event()
    bw_out = mp.Value("d", 0.0)
    proc = mp.Process(target=_cpu_mem_hog, args=(stop_flag, ready_ev, bw_out, 4, 128))
    proc.start()
    ready_ev.wait(timeout=5.0)
    time.sleep(0.15)  # let CPU threads saturate DRAM bus
    try:
        rows.append(bench_point(q, 1024, total_n=262144, mask=None, label="memhog_N=1024"))
        rows.append(bench_point(q, 262144, total_n=262144, mask=None, label="memhog_N=262144"))
    finally:
        stop_flag.value = 1
        proc.join(timeout=5.0)

    cpu_bw = round(bw_out.value, 1)
    print(f"\n  CPU DRAM reader measured bandwidth: {cpu_bw:.1f} GB/s", flush=True)
    elapsed = round(time.perf_counter() - t_all, 2)
    out = {
        "M": 2048,
        "H_q": 16,
        "H_kv": 4,
        "D": 128,
        "dtype": "float16",
        "cpu_reader_gb_s": cpu_bw,
        "elapsed_sec": elapsed,
        "rows": rows,
    }
    out_p = ROOT / "co-lead-notes/steel-bw-probe.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"DONE in {elapsed}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
