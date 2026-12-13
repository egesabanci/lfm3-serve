"""Real prompt on both chips against the GPU alone: same caches, same answer, and how fast?"""
import sys, pathlib, time, mlx.core as mx
sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
from engine.weights import load
from engine.runtime import patch_model, make_hybrid_cache
from engine.prompt import read_chunk
from engine.ne.split import SplitReader, T
from transformers import AutoTokenizer
n = int(sys.argv[2]); tok = AutoTokenizer.from_pretrained("models/LFM3-1.7B"); ids = tok(pathlib.Path(sys.argv[1]).read_text(errors="ignore"))["input_ids"][:n]
lm = patch_model(load()); t = time.perf_counter(); sr = SplitReader(lm); print(f"segments ready in {time.perf_counter() - t:.0f} s", flush=True)
f32 = lambda a: a.astype(mx.float32); logits = lambda h: f32(lm.model.embed_tokens.as_linear(h))[0, 0]
def write(h, c, k=48):
    out = [int(logits(h).argmax())]
    while len(out) < k: out.append(int(logits(lm.model(mx.array([[out[-1]]]), c)).argmax()))
    return out
def read(split):
    c = make_hybrid_cache(lm, n + 256); times = []
    for s in range(0, n, T):
        x = mx.array(ids[s:s + T])[None]; t = time.perf_counter()
        if split and s == T: sr.load_state(c)
        h = sr.read_chunk(x, c) if split and s and x.shape[1] == T else read_chunk(lm, x, c); mx.eval(h, [y.state for y in c]); times.append(time.perf_counter() - t)
    if split: sr.store_state(c, n); mx.eval([y.state for y in c])
    return h, c, times
ha, ca, ta = read(False); read(True); sr.ms = {}; hb, cb, tb = read(True)      # the second run is timed
print("chunk seconds, GPU alone:", [round(x, 2) for x in ta], "both chips:", [round(x, 2) for x in tb])
print("ms per chunk on both chips:", {k: round(v / (n // T - 1), 1) for k, v in sr.ms.items()})
rel = lambda a, b: float(mx.linalg.norm(f32(a) - f32(b)) / mx.linalg.norm(f32(a)))
for i, (a, b) in enumerate(zip(ca, cb)):
    if i in sr.globals: e = [rel(a.kernels.dequant_kv_q8(p, q, n=n, kv_stride=a.capacity, out_dtype=mx.float16), a.kernels.dequant_kv_q8(u, w, n=n, kv_stride=a.capacity, out_dtype=mx.float16)) for p, q, u, w in ((a.k_q, a.k_s, b.k_q, b.k_s), (a.v_q, a.v_s, b.v_q, b.v_s))]; print(f"layer {i}: keys {e[0]:.2e} values {e[1]:.2e}", end=" | ")
    elif i in (21, 20, 23): print(f"layer {i} state:", *(f"{rel(p, q):.2e}" for p, q in zip(a.state, b.state)), end=" | ")
p, q = (mx.log(mx.softmax(logits(h))) for h in (ha, hb)); print(f"\nlast token: KL {float((mx.exp(p) * (p - q)).sum()):.1e}")
wa, wb = write(ha, ca), write(hb, cb); same = next((i for i, (x, y) in enumerate(zip(wa, wb)) if x != y), len(wa)); print(f"writing afterwards: first {same} of {len(wa)} tokens identical |", repr(tok.decode(wb))[:150])
