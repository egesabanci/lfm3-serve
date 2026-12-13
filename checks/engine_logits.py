"""Logits of our loaded 4-bit model at the reference positions."""
import sys, pathlib, numpy as np, mlx.core as mx
sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
from engine.weights import load
ref, out, dt = pathlib.Path(sys.argv[1]), sys.argv[2], getattr(mx, sys.argv[3])
lm = load(dtype=dt); ids = np.fromfile(ref / "tokens.i32", np.int32); pos = np.fromfile(ref / "positions.i32", np.int32)
h = lm.model(mx.array(ids)[None], lm.make_cache())[0][mx.array(pos)]
print(dt, "hidden", h.dtype, "peak GB %.2f" % (mx.get_active_memory() / 1e9))
np.array(lm.model.embed_tokens.as_linear(h).astype(mx.float32)).tofile(out)
