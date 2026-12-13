"""Save one local segment (layers 3, 4, 5 = conv, sliding, conv) with real weights and real activations.

Uses tokens 2048..4095 of a real text, plus the state left by tokens 0..2047. The
MLX output is the answer the Neural Engine version must reproduce.
"""
import sys, pathlib, numpy as np, mlx.core as mx
root = pathlib.Path(__file__).parents[2]; sys.path.insert(0, str(root))
from engine.weights import load
from transformers import AutoTokenizer
out = pathlib.Path(sys.argv[1]); text = pathlib.Path(sys.argv[2]).read_text(); C = 2048
ids = AutoTokenizer.from_pretrained("models/LFM3-1.7B")(text)["input_ids"][:2 * C]; assert len(ids) == 2 * C
lm = load(); L = lm.model.layers; h = lm.model.embed_tokens(mx.array(ids)[None]); x = {}
sl = mx.arange(2 * C); causal = sl[None] <= sl[:, None]; window = causal & (sl[None] > sl[:, None] - 256)
peak = {}
for i in range(6):
    x[i] = h; l = L[i]
    h = l(h, None if l.layer_type == "conv" else window if l.layer_type == "sliding_attention" else causal)
    mx.eval(h); peak[i] = float(mx.abs(h).max())
x[6] = h
d = {"x_in": x[3][0, C:], "x_out": x[6][0, C:], "x4": x[4][0, C:], "x5": x[5][0, C:]}
for i in (3, 5):                                                      # conv state: the last 6 gated inputs
    B, _, v = mx.split(L[i].conv.in_proj(L[i].operator_norm(x[i][:, C - 6:C])), 3, -1); d[f"conv_state{i}"] = (B * v)[0]
a = L[4].self_attn; z = L[4].operator_norm(x[4][:, C - 256:C]); pos = mx.arange(C - 256, C)[None]
k = a.k_norm(a.k_proj(z).reshape(1, 256, 4, 128)).transpose(0, 2, 1, 3)
d["k_state"] = a.rope(k, 0, pos)[0]; d["v_state"] = a.v_proj(z).reshape(1, 256, 4, 128).transpose(0, 2, 1, 3)[0]
full = lambda m: mx.dequantize(m.weight, m.scales, m.biases, m.group_size, m.bits)
for i in (3, 4, 5):
    l = L[i]; mods = {"w1": l.feed_forward.w1, "w2": l.feed_forward.w2, "w3": l.feed_forward.w3}
    mods |= {"in": l.conv.in_proj, "out": l.conv.out_proj} if i != 4 else {"q": a.q_proj, "k": a.k_proj, "v": a.v_proj, "o": a.o_proj, "g": a.gate_proj}
    for n, m in mods.items(): d[f"{i}.{n}"] = full(m)
    norms = dict(n1=l.operator_norm, n2=l.post_operator_norm, n3=l.ffn_norm, n4=l.post_ffn_norm) | ({} if i != 4 else dict(qn=a.q_norm, kn=a.k_norm))
    for n, m in norms.items(): d[f"{i}.{n}"] = m.weight
    if i != 4: d[f"{i}.c"] = l.conv.conv.weight[:, :, 0]
inv = a.rope.base ** (-mx.arange(64, dtype=mx.float32) * 2 / 128); ang = mx.arange(C, 2 * C)[:, None].astype(mx.float32) * inv
d["cos"], d["sin"] = mx.cos(ang), mx.sin(ang)
m = L[3].feed_forward; y = L[3].ffn_norm(x[4][:, C:]); prod = m.w1(y).astype(mx.float32) * m.w3(y).astype(mx.float32)
print("largest value after layers 0..5:", {i: round(v, 1) for i, v in peak.items()}, "| largest SwiGLU product:", round(float(mx.abs(prod).max()), 1))
np.savez(out, **{k: np.array(v.astype(mx.float16)) for k, v in d.items()}); print("saved", len(d), "arrays,", round(out.stat().st_size / 1e6), "MB")
