"""Logits of our loaded 4-bit model at the reference positions.

Usage:
  python checks/engine_logits.py <ref_dir> <out_bin> <dtype> [--kv-bits 16|8] [--chunk 256]
  When --kv-bits 8 is passed, prefills in chunks through FixedGlobalKVCache(kv_bits=8) so every
  later chunk attends to quantized 8-bit K/V, AND decodes the last 32 positions token-by-token
  via A2-Q8 so both prefill-on-Q8 and A2-Q8 decode paths are verified against the 16-bit cache!
"""
import argparse, pathlib, sys
import numpy as np, mlx.core as mx

sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
from engine.weights import load

ap = argparse.ArgumentParser()
ap.add_argument("ref")
ap.add_argument("out")
ap.add_argument("dt")
ap.add_argument("--kv-bits", type=int, default=16, choices=[16, 8])
ap.add_argument("--chunk", type=int, default=256)
ap.add_argument("--tail-decode", type=int, default=32, help="Decode final N tokens 1-by-1 via A2 when kv-bits=8")
a = ap.parse_args()

ref, dt = pathlib.Path(a.ref), getattr(mx, a.dt)
lm = load(dtype=dt)
ids = np.fromfile(ref / "tokens.i32", np.int32)
pos = np.fromfile(ref / "positions.i32", np.int32)

if a.kv_bits == 16:
    h = lm.model(mx.array(ids)[None], lm.make_cache())[0][mx.array(pos)]
else:
    from engine.runtime import make_hybrid_cache, patch_model
    patch_model(lm)
    n = len(ids)
    cache = make_hybrid_cache(lm, capacity=n + 64, kv_bits=8, dtype=dt)
    ids_mx = mx.array(ids)[None]
    hs = []
    split = max(0, n - a.tail_decode)
    for s in range(0, split, a.chunk):
        e = min(s + a.chunk, split)
        hc = lm.model(ids_mx[:, s:e], cache)
        mx.eval(hc, *[c.state for c in cache if c.state])
        hs.append(hc[0])
    for t in range(split, n):
        ht = lm.model(ids_mx[:, t : t + 1], cache)
        mx.eval(ht, *[c.state for c in cache if c.state])
        hs.append(ht[0])
    h = mx.concatenate(hs, axis=0)[mx.array(pos)]

print(f"{dt} kv_bits={a.kv_bits} hidden={h.dtype} peak GB {mx.get_active_memory() / 1e9:.2f}")
np.array(lm.model.embed_tokens.as_linear(h).astype(mx.float32)).tofile(a.out)
