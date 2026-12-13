"""Read a prompt on two chips: local layers on the Neural Engine, global attention on the GPU.

Segments: [0 1 | first half of 2] [second half of 2 | 3 4 5 | first half of 6] ... up to
the first half of 22. Layer 22's last tokens and layer 23 run on the GPU (engine/prompt.py).
"""
import pathlib, time, warnings, shutil
import numpy as np, mlx.core as mx
from ..prompt import KEEP, read_chunk
warnings.filterwarnings("ignore")
import coremltools as ct
from .segment import build, UP_CONV, UP_ATTN, W
T = 2048
ROOT = pathlib.Path(__file__).resolve().parents[2]
F, f16 = np.float16, lambda a: np.array(a.astype(mx.float16))

def weights(l):
    # 32-bit math, then one rounding: the same weights the GPU uses. In 16 bits the CPU rounds twice and 5% of them come out one step off.
    full = lambda m: f16(mx.dequantize(m.weight, m.scales.astype(mx.float32), m.biases.astype(mx.float32), m.group_size, m.bits))
    m = l.feed_forward; p = {"w1": full(m.w1), "w2": full(m.w2), "w3": full(m.w3)}
    for n, x in dict(n1=l.operator_norm, n2=l.post_operator_norm, n3=l.ffn_norm, n4=l.post_ffn_norm).items(): p[n] = f16(x.weight)
    if l.layer_type == "conv": return p | {"in": full(l.conv.in_proj), "out": full(l.conv.out_proj), "c": f16(l.conv.conv.weight[:, :, 0])}
    a = l.self_attn; return p | {n: full(x) for n, x in dict(q=a.q_proj, k=a.k_proj, v=a.v_proj, o=a.o_proj, g=a.gate_proj).items()} | {"qn": f16(a.q_norm.weight), "kn": f16(a.k_norm.weight)}

def turn(x, pos, base):                                                # full RoPE, negative positions undo it
    ang = pos[:, None].astype(mx.float32) * base ** (-mx.arange(64, dtype=mx.float32) / 64); c, s = mx.cos(ang), mx.sin(ang)
    a, b = mx.split(x.astype(mx.float32), 2, -1); return mx.concatenate([a * c - b * s, b * c + a * s], -1)

class SplitReader:
    def __init__(self, lm, folder=ROOT / "models/ane/prompt"):
        self.lm, L = lm, lm.model.layers; g = [i for i, l in enumerate(L) if l.layer_type == "full_attention"]; self.globals = g
        self.plan, self.models, self.ms = [], [], {}
        for j, end in enumerate(g):
            s = [] if j == 0 else [(g[j - 1], "tail")]
            s += [(i, "conv" if L[i].layer_type == "conv" else "sliding") for i in range(g[j - 1] + 1 if j else 0, end)] + [(end, "head")]
            self.plan.append(s); p = pathlib.Path(folder) / f"seg{j}.mlpackage"; c = p.with_suffix(".mlmodelc")
            if not c.exists():                                              # only the compiled form is kept: it loads much faster, and the package is as big again
                p.parent.mkdir(parents=True, exist_ok=True); build([(i, k, weights(L[i])) for i, k in s], T).save(str(p)); ct.models.utils.compile_model(str(p), str(c)); shutil.rmtree(p)
            self.models.append(ct.models.CompiledMLModel(str(c), compute_units=ct.ComputeUnit.CPU_AND_NE))

    def clock(self, name, t): self.ms[name] = self.ms.get(name, 0) + 1e3 * (time.perf_counter() - t); return time.perf_counter()

    def load_state(self, cache):
        """Take the local layers' state over from the GPU caches. Needs at least 256 tokens in them."""
        self.state = {}
        for i, l in enumerate(self.lm.model.layers[:self.globals[-1]]):
            c = cache[i]
            if l.layer_type == "conv": self.state[f"c{i}"] = f16(c[0][0].astype(mx.float32).T * UP_CONV)[None, :, None]
            elif l.layer_type == "sliding_attention":
                assert c.offset >= W - 1, f"SplitReader needs >= {W - 1} tokens already read, got {c.offset}"
                n = c.keys.shape[2]; k = turn(c.keys[0], -mx.arange(c.offset - n, c.offset), l.self_attn.rope.base)      # 255 kept, the oldest slot is never read
                for name, t in (("k", k), ("v", c.values[0])): self.state[f"{name}{i}"] = f16(mx.pad(t.transpose(0, 2, 1), [(0, 0), (0, 0), (W - n, 0)]))[:, :, None]

    def store_state(self, cache, offset):
        for i, l in enumerate(self.lm.model.layers[:self.globals[-1]]):
            c = cache[i]
            if l.layer_type == "conv": c[0] = (mx.array(self.state[f"c{i}"])[0, :, 0].T.astype(mx.float32) / UP_CONV).astype(mx.float16)[None]; c.offset = offset
            elif l.layer_type == "sliding_attention":
                k, v = (mx.array(self.state[f"{n}{i}"])[:, :, 0, 1:].transpose(0, 2, 1) for n in "kv"); c.offset = offset
                c.keys = turn(k, mx.arange(offset - W + 1, offset), l.self_attn.rope.base).astype(mx.float16)[None]; c.values = v[None]

    def read_chunk(self, ids, cache):
        """Exactly T tokens, with at least 256 already read. Returns the last token's hidden state."""
        L = self.lm.model.layers; start = cache[self.globals[0]].offset; t = time.perf_counter()
        x, o = f16(self.lm.model.embed_tokens(ids)[0].T)[None, :, None], None; t = self.clock("copy", t)
        for j, (m, s) in enumerate(zip(self.models, self.plan)):
            feed = {"x": x} | ({"o": o} if j else {}) | {k: v for k, v in self.state.items() if int(k[1:]) in [i for i, _ in s]}
            r = m.predict(feed); t = self.clock("neural engine", t)
            r = {k: v.astype(F) for k, v in r.items()}                 # coremltools always hands back 32 bits
            x = r["y"]
            self.state |= {k[:-4]: v for k, v in r.items() if k.endswith("_new")}
            l, c = L[s[-1][0]], cache[s[-1][0]]; a = l.self_attn
            k, v = (mx.array(r[n + "_out"])[:, :, 0].transpose(0, 2, 1)[None] for n in "kv"); c.append(a.rope(k, start), v)
            n = KEEP if j == len(self.plan) - 1 else T                 # after layer 22 only the last tokens are read
            q = mx.array(r["q_out"][:, :, 0, T - n:]).transpose(0, 2, 1)[None]; g = mx.sigmoid(mx.array(r["g_out"][0, :, 0, T - n:]).astype(mx.float32)).astype(mx.float16)
            q = a.rope(q, start + T - n); mx.eval(q, g, c.state); t = self.clock("copy", t)
            out = c.attend(q, scale=a.scale)[0] * g[..., None]         # 16, n, 128
            if n == T: out = (out * UP_ATTN).transpose(0, 2, 1).reshape(1, 2048, 1, T)
            mx.eval(out); t = self.clock("attention", t)
            if n == T: o = np.array(out); t = self.clock("copy", t)
        h = mx.array(x[0, :, 0, T - KEEP:]).T[None]; self.last_x = x
        h = h + l.post_operator_norm(a.o_proj(out.transpose(1, 0, 2).reshape(1, KEEP, -1))); h = h + l.post_ffn_norm(l.feed_forward(l.ffn_norm(h)))
        for l, c in zip(L[self.globals[-1] + 1:], cache[self.globals[-1] + 1:]): c.offset += T - KEEP; h = l(h, None, c)
        h = self.lm.model.embedding_norm(h[:, -1:]); mx.eval(h, [c.state for c in cache[self.globals[-1] + 1:]]); self.clock("last layers", t); return h

    def read(self, ids, cache, on_chunk=None):
        """Read a prompt of any length into an empty cache. Returns the last token's hidden state.

        The first chunk and a last short one run on the GPU alone. on_chunk(tokens_read, hidden) runs after every chunk.
        """
        L = self.lm.model.layers; n = len(ids); full = n - n % T; split = full >= 2 * T
        for s in range(0, n, T):
            x = mx.array(ids[s:s + T], dtype=mx.int32)[None]
            if split and s == full: self.store_state(cache, full)
            if split and s == T: self.load_state(cache)
            h = self.read_chunk(x, cache) if split and T <= s < full else read_chunk(self.lm, x, cache)
            mx.eval(h, [c.state for c in cache])
            if on_chunk: on_chunk(min(s + T, n), h)
        if split and full == n: self.store_state(cache, full); mx.eval([c.state for c in cache])
        return h
