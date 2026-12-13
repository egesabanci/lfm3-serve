"""Continuing, going back and stopping must leave the same state as reading everything fresh."""
import pathlib, sys, mlx.core as mx
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from transformers import AutoTokenizer
from engine.runtime import generate_greedy
from engine.session import Sampler, Session, Stopped
from engine.weights import load
tok = AutoTokenizer.from_pretrained("models/LFM3-1.7B"); text = tok.encode(pathlib.Path(sys.argv[1]).read_text(errors="ignore"), add_special_tokens=False); eos = {tok.eos_token_id}
lm = load(); greedy = Sampler(0, 0, 1); ok = True
out = lambda s, n=40, **k: [t for new in s.write(n, greedy, eos, **k) for t in new]
def same(name, a, b):
    global ok
    i = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b))); good = i == len(a) == len(b); ok &= good; print(("ok    " if good else "DIFFERS at %d  " % i) + name, flush=True)
def fresh(ids, n=40, **k): s = Session(lm, 16384); s.read(ids); return out(s, n, **k)

p = text[:700]; s = Session(lm, 16384); s.read(p); a = out(s)
same("short prompt, same as the plain engine", a, generate_greedy(lm, p, max_new_tokens=40, speculative=True, eos_token_ids=eos).tokens); same("guessing on and off", a, fresh(p, guess=False))
q = p + a[:-1] + text[900:1000]; s.read(q); assert s.read_stats["reused"] == len(p) + len(a) - 1, s.read_stats; same("second turn, continued", out(s), fresh(q))
s.read(p); assert s.read_stats["read"] == 0; same("asked again, nothing reread", out(s), a)
r = p + text[5000:5300]; s.read(r); assert s.read_stats["reused"] == len(p); 
z = Session(lm, 16384); z.read(p); z.read(r)                  # the same chunks, but nothing written in between
d = max(float(mx.abs(x.astype(mx.float32) - y.astype(mx.float32)).max()) for c, e in zip(s.cache, z.cache) for x, y in ([(c.k_q[:, :, :len(r)], e.k_q[:, :, :len(r)]), (c.v_s[:, :, :len(r)], e.v_s[:, :, :len(r)])] if hasattr(c, "k_q") else zip(c.state, e.state)))
ok &= d == 0; print("ok    " if d == 0 else "WRONG ", f"going back leaves the exact same state, biggest difference {d}"); g, w = out(s), out(z); same("went back to the first prompt, new question", g, w)
f = fresh(r); i = next((i for i, (x, y) in enumerate(zip(g, f)) if x != y), None)
if i is not None:                                             # other chunk sizes round differently, so a near tie may flip
    t = Session(lm, 16384); t.read(r + f[:i]); l = lm.model.embed_tokens.as_linear(t.hidden)[0, 0].astype(mx.float32); gap = abs(float(l[g[i]] - l[f[i]])); ok &= gap < .1; print(f"      read in one piece instead of two: differs at token {i}, where the two choices are {gap:.4f} apart (top value {float(l.max()):.2f})")
long = text[:9000]; s = Session(lm, 16384); n = []
try: s.read(long, lambda d, t: n.append(d), lambda: len(n) >= 3)
except Stopped: print("      stopped after", len(s.tokens), "tokens")
s.read(long); assert s.read_stats["reused"] == 6144, s.read_stats; b = out(s); same("long prompt on both chips, stopped and continued", b, fresh(long))
more = long + b[:-1] + text[9000:13000]; s.read(more); c = out(s); same("long second turn on both chips", c, fresh(more))
s.read(long); same("back to the long prompt", out(s), b)
print("ALL OK" if ok else "SOMETHING DIFFERS")
