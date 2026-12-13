"""Logits from MLX-VLM at the reference positions, in one pass or in chunks."""
import sys, pathlib, time, numpy as np, mlx.core as mx
from mlx_vlm.utils import load_model
path, ref, out, chunk = sys.argv[1], pathlib.Path(sys.argv[2]), sys.argv[3], int(sys.argv[4])
m = load_model(pathlib.Path(path)); lm = m.language_model
ids = np.fromfile(ref / "tokens.i32", np.int32); pos = np.fromfile(ref / "positions.i32", np.int32)
cache = lm.make_cache(); rows = []; t = time.time()
for i in range(0, len(ids), chunk):
    h = lm.model(mx.array(ids[i:i + chunk])[None], cache)[0]
    want = [int(p) - i for p in pos if i <= p < i + chunk]
    if want:
        rows.append(np.array(lm.model.embed_tokens.as_linear(h[mx.array(want)]).astype(mx.float32)))
    else:
        mx.eval(h)
print(f"chunk {chunk}: {time.time()-t:.1f} s, weights {lm.model.layers[0].feed_forward.w1.weight.dtype}")
np.concatenate(rows).tofile(out)
