"""Predict full-context speed in about a minute instead of 15.

Runs the real model on top of a cache filled with synthetic keys and values.
Times one prompt chunk and a few writing steps (plus optional M=8 verify steps)
at several depths, then adds the chunk times up to a full prompt.
Speed only: the output is meaningless.
"""
import argparse, json, pathlib, subprocess, sys, time
import mlx.core as mx
from mlx_vlm.utils import load_model

sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="qad", help="qad, or a model folder")
ap.add_argument("--engine", choices=["stock", "q8", "fp16-fast"], default="stock",
                help="stock MLX cache, or our fixed-capacity A2/A3 engine (q8 or fp16-fast)")
ap.add_argument("--ctx", type=int, default=262144)
ap.add_argument("--depths", type=int, nargs="+", default=[0, 65536, 131072, 258048])
ap.add_argument("--chunk", type=int, default=2048)
ap.add_argument("--steps", type=int, default=6)
ap.add_argument("--verify-m", type=int, default=8, help="Batch size to time speculative verify (0 to skip)")
ap.add_argument("--out")
a = ap.parse_args()

if a.model == "qad":
    from engine.weights import load
    lm = load()
else:
    lm = load_model(pathlib.Path(a.model)).language_model

if a.engine != "stock":
    from engine.cache import FixedGlobalKVCache
    from engine.runtime import make_hybrid_cache, patch_model
    patch_model(lm)

mx.eval(lm.parameters()); mx.random.seed(0)
kinds = [l.layer_type for l in lm.layers]
swap = lambda: subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout.split()[5]
ids = lambda n: mx.random.randint(0, 120000, (1, n))

def forward(x, cache):
    h = lm.model(x, cache)[:, -1:]
    return mx.argmax(lm.model.embed_tokens.as_linear(h), -1)

def forward_all(x, cache):
    h = lm.model(x, cache)
    return mx.argmax(lm.model.embed_tokens.as_linear(h), -1)

def cache_at(depth):
    cap = depth + a.chunk + 512
    if a.engine == "stock":
        cache = lm.make_cache(); mx.eval(forward(ids(512), cache))
        mx.eval([c.state for c in cache])
        for kind, c in zip(kinds, cache):
            if kind != "full_attention": continue
            dt = c.keys.dtype
            c.keys, c.values = ((mx.random.normal((1, 4, cap, 128)) * 0.25).astype(dt) for _ in range(2))
            c.offset = max(depth, 0); mx.eval(c.keys, c.values)
        return cache

    kv_bits = 8 if a.engine == "q8" else 16
    cache = make_hybrid_cache(lm, capacity=cap, kv_bits=kv_bits, dtype=mx.float16)
    # Seed local SWA & ShortConv states with 512 real tokens, then set global cache to exact synthetic depth
    mx.eval(forward(ids(512), cache))
    mx.eval([c.state for c in cache if c.state])
    for kind, c in zip(kinds, cache):
        if kind == "full_attention":
            c.fill_synthetic(max(depth, 0))
            mx.eval(c.state)
    return cache

start = swap(); rows = []
for d in a.depths:
    cache = cache_at(d); x = ids(a.chunk); mx.eval(x)
    t = time.perf_counter(); y = forward(x, cache); mx.eval(y, [c.state[0] for c in cache if c.state]); chunk_s = time.perf_counter() - t
    mx.eval(forward(y, cache)); ts = []
    for _ in range(a.steps):
        t = time.perf_counter(); y = forward(y, cache); mx.eval(y); ts.append(time.perf_counter() - t)
    v_ms = None
    if a.verify_m > 1:
        xv = ids(a.verify_m); mx.eval(xv)
        mx.eval(forward_all(xv, cache))  # warmup
        vts = []
        for _ in range(4):
            t = time.perf_counter(); yv = forward_all(xv, cache); mx.eval(yv); vts.append(time.perf_counter() - t)
        v_ms = sorted(vts)[len(vts) // 2] * 1e3
    rows.append((d, chunk_s, sorted(ts)[len(ts) // 2], v_ms)); del cache; mx.clear_cache()
    v_str = f"   verify({a.verify_m}) {v_ms:.1f} ms" if v_ms is not None else ""
    print(f"depth {d:>6}: chunk of {a.chunk} {chunk_s:.2f} s ({a.chunk/chunk_s:.0f} tok/s)   write {1/rows[-1][2]:.1f} tok/s ({rows[-1][2]*1e3:.1f} ms){v_str}")

# chunk time grows linearly with depth: least squares, then sum over all chunks
n = len(rows); mxd = sum(r[0] for r in rows) / n; my = sum(r[1] for r in rows) / n
b = sum((r[0] - mxd) * (r[1] - my) for r in rows) / sum((r[0] - mxd) ** 2 for r in rows); c0 = my - b * mxd
pred = lambda N: sum(c0 + b * k * a.chunk for k in range(N // a.chunk))
res = dict(
    model=a.model, engine=a.engine, chunk=a.chunk,
    predicted_prompt_s={N: round(pred(N), 1) for N in (8192, 32768, 65536, 131072, a.ctx)},
    write_tps={r[0]: round(1 / r[2], 1) for r in rows},
    write_ms={r[0]: round(r[2] * 1e3, 1) for r in rows},
    verify_ms={r[0]: round(r[3], 1) for r in rows if r[3] is not None},
    peak_gb=round(mx.get_peak_memory() / 1e9, 2),
    swap=[start, swap()],
)
print(json.dumps(res))
if a.out: pathlib.Path(a.out).write_text(json.dumps(res, indent=1))
