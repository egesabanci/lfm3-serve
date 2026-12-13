"""1. Does the exported segment match the normal cached path? 2. Do all 24 layers stay inside FP16 range?"""
import sys, pathlib, numpy as np, mlx.core as mx
sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
from engine.weights import load
from transformers import AutoTokenizer
from mlx_vlm.models.lfm3 import language as LM
seg, text, n = np.load(sys.argv[1]), pathlib.Path(sys.argv[2]).read_text(errors="ignore"), int(sys.argv[3])
tok = AutoTokenizer.from_pretrained("models/LFM3-1.7B"); lm = load(); L = lm.model.layers; idx = {id(l): i for i, l in enumerate(L)}
out, stats = {}, {}; old = LM.DecoderLayer.__call__; oldm = LM.MLP.__call__
def rec(i, name, a):
    a = a.astype(mx.float32); v = mx.stack([mx.abs(a).max(), mx.sqrt((a * a).mean(-1)).max(), mx.sqrt((a * a).mean(-1)).min()]); stats.setdefault((i, name), []).append(v)
def layer(self, x, *a, **k):
    i = idx[id(self)]; self.feed_forward._i = i; y = old(self, x, *a, **k); out[i] = y; rec(i, "x", y); return y
def mlp(self, x):
    p = LM.nn.silu(self.w1(x).astype(mx.float32)) * self.w3(x).astype(mx.float32); rec(self._i, "product", p); r = oldm(self, x); rec(self._i, "mlp out", r); return r
LM.DecoderLayer.__call__ = layer; LM.MLP.__call__ = mlp
def run(ids):
    c = lm.make_cache()
    for s in range(0, len(ids), 2048): h = lm.model(mx.array(ids[s:s + 2048])[None], c); mx.eval(h, stats)
run(tok(pathlib.Path(sys.argv[4]).read_text())["input_ids"][:4096])
for i, k in ((2, "x_in"), (3, "x4"), (4, "x5"), (5, "x_out")):
    a, b = np.array(out[i][0].astype(mx.float32)), seg[k].astype(np.float32)
    print(f"after layer {i}: relative difference {np.linalg.norm(a - b) / np.linalg.norm(a):.2e}")
stats.clear(); ids = tok(text)["input_ids"][:n]; run(ids); print("range scan on", len(ids), "tokens")
for name in ("x", "product", "mlp out"):
    s = {i: np.array(mx.stack(v)) for (i, m), v in stats.items() if m == name}
    print(f"{name}: biggest value", max((round(float(v[:, 0].max()), 1), i) for i, v in s.items()), "biggest rms", max((round(float(v[:, 1].max()), 2), i) for i, v in s.items()), "smallest rms", min((round(float(v[:, 2].min()), 5), i) for i, v in s.items()), "(value, layer)")
