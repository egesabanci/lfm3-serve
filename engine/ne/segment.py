"""LFM3 local layers as Core ML programs for the Neural Engine.

Tokens lie on the last axis: (1, 2048, 1, T). Chunks have a fixed length T.
Sliding layers keep their last 256 keys unrotated. Full RoPE only depends on the
distance between tokens, so every chunk can use positions 0 .. T+255.
The first chunk has no saved state and is not supported here: run it on the GPU.
"""
import numpy as np, coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
D, W, F = 2048, 256, np.float16

def lin(x, w): return mb.conv(x=x, weight=w[:, :, None, None])

def rms(x, w, axis=1, eps=1e-5, up=4.0, pre=1.0):
    """RMSNorm. `up` lifts small values before squaring, so they survive FP16.
    `pre` says the input is already that many times too big. The norm cancels it exactly."""
    y = mb.mul(x=x, y=F(up)) if up != 1 else x; up = up * pre; m = mb.reduce_mean(x=mb.mul(x=y, y=y), axes=[axis], keep_dims=True)
    shape = [1, 1, 1, 1]; shape[axis] = -1
    return mb.mul(x=mb.mul(x=y, y=mb.rsqrt(x=m, epsilon=F(eps * up * up))), y=w.reshape(shape))

# The Neural Engine drops tiny products. These factors lift the input of a layer's last
# matrix, and the norm right after it divides them out again.
UP_CONV, UP_ATTN, UP_MLP = 32.0, 16.0, 4.0

def lin_norm(x, w, n, k): return rms(lin(mb.mul(x=x, y=F(k)), w), n, up=1.0, pre=k)

# The built-in silu and sigmoid are 3.7% off on the M3's Neural Engine. Built from exp they are 0.05% off.
def silu(t):
    a = mb.abs(x=t); e = mb.exp(x=mb.mul(x=a, y=F(-1)))
    return mb.sub(x=mb.relu(x=t), y=mb.mul(x=a, y=mb.real_div(x=e, y=mb.add(x=e, y=F(1)))))

def sigmoid(t): return mb.real_div(x=F(1), y=mb.add(x=mb.exp(x=mb.mul(x=mb.clip(x=t, alpha=F(-10), beta=F(10)), y=F(-1))), y=F(1)))

def mlp(x, p):
    h = rms(x, p["n3"]); h = mb.mul(x=silu(lin(h, p["w1"])), y=lin(h, p["w3"]))
    return mb.add(x=x, y=lin_norm(h, p["w2"], p["n4"], UP_MLP))

def conv_layer(x, p, state, T):
    b, c, v = mb.split(x=lin(rms(x, p["n1"]), p["in"]), num_splits=3, axis=1)
    g = mb.concat(values=[state, mb.mul(x=mb.mul(x=b, y=F(UP_CONV)), y=v)], axis=3)   # the saved state is UP_CONV times too big as well
    y = mb.mul(x=c, y=mb.conv(x=g, weight=p["c"][:, None, None, :], groups=D, pad_type="valid"))
    return mlp(mb.add(x=x, y=rms(lin(y, p["out"]), p["n2"], up=1.0, pre=UP_CONV)), p), mb.slice_by_size(x=g, begin=[0, 0, 0, T], size=[1, D, 1, 6])

def sliding_layer(x, p, ks, vs, T, base=1e4):
    B = T // W; z = rms(x, p["n1"]); rs = lambda t, *s: mb.reshape(x=t, shape=s)
    ang = np.arange(T + W)[None] * (base ** (-np.arange(64) / 64))[:, None]; cos, sin = np.cos(ang).astype(F), np.sin(ang).astype(F)
    def rope(t, c, s):                                                  # t: heads, 128, 1, length
        a, b = mb.split(x=t, num_splits=2, axis=1); c, s = c[None, :, None], s[None, :, None]
        return mb.concat(values=[mb.sub(x=mb.mul(x=a, y=c), y=mb.mul(x=b, y=s)), mb.add(x=mb.mul(x=b, y=c), y=mb.mul(x=a, y=s))], axis=1)
    q = rope(rms(rs(lin(z, p["q"]), 16, 128, 1, T), p["qn"], up=1.0), cos[:, W:], sin[:, W:])
    k = mb.concat(values=[ks, rms(rs(lin(z, p["k"]), 4, 128, 1, T), p["kn"], up=1.0)], axis=3)
    v = mb.concat(values=[vs, rs(lin(z, p["v"]), 4, 128, 1, T)], axis=3)
    def blocks(t):                                                      # block b sees keys of blocks b-1 and b
        part = lambda at: rs(mb.slice_by_size(x=t, begin=[0, 0, 0, at], size=[4, 128, 1, T]), 4, 128, B, W)
        return mb.concat(values=[part(0), part(W)], axis=3)             # 4, 128, B, 2W
    q = rs(mb.transpose(x=rs(q, 4, 4, 128, B, W), perm=[0, 3, 1, 4, 2]), 4 * B, 1, 4 * W, 128)     # one batch axis: the compiler refuses two
    s = mb.matmul(x=mb.mul(x=q, y=F(128 ** -0.5)), y=rs(mb.transpose(x=blocks(rope(k, cos, sin)), perm=[0, 2, 1, 3]), 4 * B, 1, 128, 2 * W))
    i, j = np.arange(W)[:, None], np.arange(2 * W)[None]
    mask = np.where((j > i) & (j <= i + W), 0, -3e4).astype(F)
    s = mb.softmax(x=mb.add(x=s, y=np.tile(mask, (4, 1))[None, None]), axis=-1)
    o = mb.matmul(x=s, y=rs(mb.transpose(x=blocks(v), perm=[0, 2, 3, 1]), 4 * B, 1, 2 * W, 128))
    o = rs(mb.transpose(x=rs(o, 4, B, 4, W, 128), perm=[0, 2, 4, 1, 3]), 1, 16, 128, T)
    o = mb.mul(x=o, y=sigmoid(rs(lin(z, p["g"]), 1, 16, 1, T)))
    h = mb.add(x=x, y=lin_norm(rs(o, 1, D, 1, T), p["o"], p["n2"], UP_ATTN))
    last = lambda t: mb.slice_by_size(x=t, begin=[0, 0, 0, T], size=[4, 128, 1, W])
    return mlp(h, p), last(k), last(v)

def head(x, p, T):
    """First half of a global layer: everything before RoPE. Attention itself runs on the GPU."""
    z = rms(x, p["n1"]); rs = lambda t, *s: mb.reshape(x=t, shape=s)
    return {"q": rms(rs(lin(z, p["q"]), 16, 128, 1, T), p["qn"], up=1.0), "k": rms(rs(lin(z, p["k"]), 4, 128, 1, T), p["kn"], up=1.0),
            "v": rs(lin(z, p["v"]), 4, 128, 1, T), "g": lin(z, p["g"])}

def tail(x, o, p):
    """Second half of a global layer. `o` is the gated attention output, UP_ATTN times too big."""
    return mlp(mb.add(x=x, y=rms(lin(o, p["o"]), p["n2"], up=1.0, pre=UP_ATTN)), p)

def build(layers, T):
    """layers: list of (index, kind, weights), kind = conv, sliding, head or tail. Returns a Core ML model."""
    specs = {"x": (1, D, 1, T)}
    for i, kind, _ in layers:
        if kind == "conv": specs[f"c{i}"] = (1, D, 1, 6)
        elif kind == "sliding": specs |= {f"k{i}": (4, 128, 1, W), f"v{i}": (4, 128, 1, W)}
        elif kind == "tail": specs["o"] = (1, D, 1, T)
    def body(a):
        x, out = a["x"], []
        for i, kind, p in layers:
            if kind == "conv": x, c = conv_layer(x, p, a[f"c{i}"], T); out.append(mb.identity(x=c, name=f"c{i}_new"))
            elif kind == "sliding": x, k, v = sliding_layer(x, p, a[f"k{i}"], a[f"v{i}"], T); out += [mb.identity(x=k, name=f"k{i}_new"), mb.identity(x=v, name=f"v{i}_new")]
            elif kind == "tail": x = tail(x, a["o"], p)
            else: out += [mb.identity(x=t, name=f"{n}_out") for n, t in head(x, p, T).items()]
        return (mb.identity(x=x, name="y"), *out)
    ns = {}; names = ", ".join(specs)                                 # mb.program reads the argument names
    exec(f"def prog({names}): return body(dict({', '.join(f'{n}={n}' for n in specs)}))", {"body": body}, ns)
    prog = mb.program(input_specs=[mb.TensorSpec(s, types.fp16) for s in specs.values()], opset_version=ct.target.macOS15)(ns["prog"])
    names = [o.name for o in prog.functions["main"].outputs]           # without this Core ML returns 32-bit outputs
    return ct.convert(prog, outputs=[ct.TensorType(name=n, dtype=np.float16) for n in names], minimum_deployment_target=ct.target.macOS15, compute_units=ct.ComputeUnit.CPU_AND_NE)
