"""1. Which tokens of layer 23's saved state differ, and is that normal noise? 2. Speed of both chips at full depth."""
import sys, pathlib, time, numpy as np, mlx.core as mx
sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
from engine.weights import load
from engine.runtime import patch_model, make_hybrid_cache
from engine.prompt import read_chunk
from engine.ne.split import SplitReader, T
from transformers import AutoTokenizer
ids = AutoTokenizer.from_pretrained("models/LFM3-1.7B")(pathlib.Path(sys.argv[1]).read_text(errors="ignore"))["input_ids"]; f32 = lambda a: a.astype(mx.float32)
lm = patch_model(load()); t = time.perf_counter(); sr = SplitReader(lm); print(f"segments ready in {time.perf_counter() - t:.0f} s", flush=True)
def read(n, split=False, m=lm, dt=mx.float16, at=0):
    c = make_hybrid_cache(m, n + 256, dtype=dt)
    for s in range(at, at + n, T):
        x = mx.array(ids[s:s + T])[None]
        if split and s == at + T: sr.load_state(c)
        h = sr.read_chunk(x, c) if split and s > at else read_chunk(m, x, c); mx.eval(h, [y.state for y in c])
    return f32(c[23][0])[0], f32(h)[0, 0]
bf = patch_model(load(dtype=mx.bfloat16)); err = lambda a, b: [f"{float(x):.3f}" for x in mx.linalg.norm(a - b, axis=-1) / mx.linalg.norm(a, axis=-1)]
for at in (0, 4096, 8192, 12288):
    (a, ha), (b, hb), (d, hd) = read(4096, at=at), read(4096, True, at=at), read(4096, m=bf, dt=mx.bfloat16, at=at)
    print(f"text at {at}: size of the 6 saved tokens", [f"{float(x):.1f}" for x in mx.linalg.norm(a, axis=-1)], "| error, both chips:", err(a, b), "| error, BF16 on the GPU:", err(a, d), f"| final output: {float(mx.linalg.norm(ha - hb) / mx.linalg.norm(ha)):.4f} and {float(mx.linalg.norm(ha - hd) / mx.linalg.norm(ha)):.4f}", flush=True)
del bf; mx.clear_cache()
N = 262144; c = make_hybrid_cache(lm, N); x = mx.array(ids[:T])[None]; mx.eval(read_chunk(lm, x, c), [y.state for y in c]); sr.load_state(c); x = mx.array(ids[T:2 * T])[None]
for depth in (T, 131072, 258048):
    for y in c:
        if hasattr(y, "fill_synthetic"): y.fill_synthetic(depth); mx.eval(y.state); mx.clear_cache()      # one layer at a time, or it needs 9 GB
    mx.reset_peak_memory(); r = []
    for _ in range(3):
        for y in c:
            if hasattr(y, "fill_synthetic"): y.offset = depth
        sr.ms = {}; t = time.perf_counter(); sr.read_chunk(x, c); r.append((time.perf_counter() - t, dict(sr.ms)))
    b = min(r, key=lambda z: z[0]); print(f"depth {depth}: chunk {b[0]:.2f} s", {k: round(v) for k, v in b[1].items()}, flush=True)
    print("   peak GPU memory %.2f GB" % (mx.get_peak_memory() / 1e9))
