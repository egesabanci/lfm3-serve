"""Does the Neural Engine's error in layers 3-5 change the model's answers? Same tokens, only that segment swapped."""
import sys, pathlib, numpy as np, mlx.core as mx
sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
from engine.weights import load
from transformers import AutoTokenizer
from mlx_vlm.models.lfm3 import language as LM
C = 2048; ids = AutoTokenizer.from_pretrained("models/LFM3-1.7B")(pathlib.Path(sys.argv[1]).read_text())["input_ids"][:2 * C]
ne = np.load(sys.argv[2]); old = LM.DecoderLayer.__call__; swap = {}
def layer(self, x, *a, **k):
    y = old(self, x, *a, **k); t = swap.get(id(self)); return y if t is None or y.shape[1] != C else t.astype(y.dtype)
LM.DecoderLayer.__call__ = layer
def run(lm, value=None):
    swap.clear(); c = lm.make_cache(); h = lm.model(mx.array(ids[:C])[None], c); mx.eval(h)
    if value is not None: swap[id(lm.model.layers[5])] = value
    h = lm.model(mx.array(ids[C:])[None], c); o = lm.model.embed_tokens.as_linear(h[0]).astype(mx.float32); mx.eval(o); return o
def compare(name, a, b):
    p, q = mx.log(mx.softmax(a, -1) + 1e-30), mx.log(mx.softmax(b, -1) + 1e-30); kl = (mx.exp(p) * (p - q)).sum(-1)
    print(f"{name}: same top token {100 * float((a.argmax(-1) == b.argmax(-1)).mean()):.2f}%  KL mean {float(kl.mean()):.2e} max {float(kl.max()):.2e}  (2,048 positions)")
lm = load(); base = run(lm); compare("Neural Engine layers 3-5 against all GPU", base, run(lm, mx.array(ne)[None]))
bf = load(dtype=mx.bfloat16); compare("for scale, BF16 against FP16 on the GPU", base, run(bf))
