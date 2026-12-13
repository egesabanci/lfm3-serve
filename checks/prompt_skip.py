"""Is the shorter prompt path exact, and how much does it save at full depth?"""
import sys, pathlib, time, mlx.core as mx
sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
from engine.weights import load
from engine.runtime import patch_model, make_hybrid_cache
from engine.prompt import read_chunk
from transformers import AutoTokenizer
ids = AutoTokenizer.from_pretrained("models/LFM3-1.7B")(pathlib.Path(sys.argv[1]).read_text(errors="ignore"))["input_ids"]
lm = patch_model(load()); f32 = lambda t: t.astype(mx.float32)
full = lambda x, c: lm.model(x, c)[:, -1:]
def run(step, n, C=2048):
    c = make_hybrid_cache(lm, 8192)
    for s in range(0, n, C): h = step(mx.array(ids[s:min(s + C, n)])[None], c); mx.eval(h, [x.state for x in c])
    return f32(lm.model.embed_tokens.as_linear(h))[0, 0], c
for n in (4096, 4101, 3000):                                   # full chunks, a last chunk of 5 tokens, an uneven one
    (a, ca), (b, cb) = run(full, n), run(lambda x, c: read_chunk(lm, x, c), n)
    diff = max(float(mx.abs(f32(x) - f32(y)).max()) for p, q in zip(ca, cb) for x, y in zip(p.state, q.state))
    p, q = mx.log(mx.softmax(a)), mx.log(mx.softmax(b))
    print(f"{n} tokens: logits differ by at most {float(mx.abs(a - b).max()):.4f}, KL {float((mx.exp(p) * (p - q)).sum()):.1e}, same token {int(a.argmax()) == int(b.argmax())}, caches differ by at most {diff:.2e}, offsets equal {[x.offset for x in ca] == [x.offset for x in cb]}", flush=True)
N = 262144; c = make_hybrid_cache(lm, N); mx.eval(full(mx.array(ids[:512])[None], c), [x.state for x in c])
for depth in (0, 131072, 258048):
    r = []
    for step in (full, lambda x, c: read_chunk(lm, x, c)):
        t = []
        for _ in range(3):
            for x in c:
                if hasattr(x, "fill_synthetic"): x.fill_synthetic(depth) if depth and not t else setattr(x, "offset", depth)
            mx.eval([x.state for x in c]); s = time.perf_counter(); mx.eval(step(mx.array(ids[512:2560])[None], c), [x.state for x in c]); t.append(time.perf_counter() - s)
        r.append(min(t))
    print(f"depth {depth}: chunk of 2048 {r[0]:.2f} s -> {r[1]:.2f} s ({100 * (1 - r[1] / r[0]):.0f}% less)", flush=True)
