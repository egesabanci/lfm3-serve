"""Predict full-context speed in about a minute instead of 15.

Runs the real model on top of a cache filled with synthetic keys and values.
Times one prompt chunk and a few writing steps at several depths, then adds the
chunk times up to a full prompt. Speed only: the output is meaningless.
"""
import argparse, json, pathlib, subprocess, sys, time
import mlx.core as mx
from mlx_vlm.utils import load_model

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="qad", help="qad, or a model folder")
ap.add_argument("--ctx", type=int, default=262144)
ap.add_argument("--depths", type=int, nargs="+", default=[0, 65536, 131072, 258048])
ap.add_argument("--chunk", type=int, default=2048)
ap.add_argument("--steps", type=int, default=6)
ap.add_argument("--out")
a = ap.parse_args()
if a.model == "qad":
    sys.path.insert(0, str(pathlib.Path(__file__).parents[1])); from engine.weights import load; lm = load()
else:
    lm = load_model(pathlib.Path(a.model)).language_model
mx.eval(lm.parameters()); mx.random.seed(0)
kinds = [l.layer_type for l in lm.layers]
swap = lambda: subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout.split()[5]
ids = lambda n: mx.random.randint(0, 120000, (1, n))

def forward(x, cache):
    h = lm.model(x, cache)[:, -1:]
    return mx.argmax(lm.model.embed_tokens.as_linear(h), -1)

def cache_at(depth):
    cache = lm.make_cache(); mx.eval(forward(ids(512), cache))   # real state for the local layers
    mx.eval([c.state for c in cache])
    for kind, c in zip(kinds, cache):
        if kind != "full_attention": continue
        dt = c.keys.dtype; cap = depth + a.chunk + 256
        c.keys, c.values = ((mx.random.normal((1, 4, cap, 128)) * 0.25).astype(dt) for _ in range(2))
        c.offset = max(depth, 0); mx.eval(c.keys, c.values)
    return cache

start = swap(); rows = []
for d in a.depths:
    cache = cache_at(d); x = ids(a.chunk); mx.eval(x)
    t = time.perf_counter(); y = forward(x, cache); mx.eval(y, [c.state[0] for c in cache]); chunk_s = time.perf_counter() - t
    mx.eval(forward(y, cache)); ts = []
    for _ in range(a.steps):
        t = time.perf_counter(); y = forward(y, cache); mx.eval(y); ts.append(time.perf_counter() - t)
    rows.append((d, chunk_s, sorted(ts)[len(ts) // 2])); del cache; mx.clear_cache()
    print(f"depth {d:>6}: chunk of {a.chunk} {chunk_s:.2f} s ({a.chunk/chunk_s:.0f} tok/s)   write {1/rows[-1][2]:.1f} tok/s")
# chunk time grows linearly with depth: least squares, then sum over all chunks
n = len(rows); mxd = sum(r[0] for r in rows) / n; my = sum(r[1] for r in rows) / n
b = sum((r[0] - mxd) * (r[1] - my) for r in rows) / sum((r[0] - mxd) ** 2 for r in rows); c0 = my - b * mxd
pred = lambda N: sum(c0 + b * k * a.chunk for k in range(N // a.chunk))
res = dict(model=a.model, chunk=a.chunk, predicted_prompt_s={N: round(pred(N), 1) for N in (8192, 32768, 65536, 131072, a.ctx)},
           write_tps={r[0]: round(1 / r[2], 1) for r in rows}, peak_gb=round(mx.get_peak_memory() / 1e9, 2), swap=[start, swap()])
print(json.dumps(res))
if a.out: pathlib.Path(a.out).write_text(json.dumps(res, indent=1))
