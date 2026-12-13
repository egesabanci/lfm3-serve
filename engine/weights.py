"""Load LFM3-1.7B-QAD-Q4_0.gguf into the MLX model without requantizing the linear layers.

Q4_0 stores 32 weights as one fp16 scale d plus 4-bit codes q, with w = d * (q - 8).
MLX stores w = scale * q + bias, so scale = d and bias = -8 * d is the same number.
The Q6_K embedding has no MLX equivalent. It is unpacked and stored again in 8 bits.
"""
import pathlib
import numpy as np, mlx.core as mx, mlx.nn as nn
from gguf import GGUFReader, dequantize
from mlx_vlm.utils import load_model

NAMES = {"ffn_gate": "feed_forward.w1", "ffn_up": "feed_forward.w3", "ffn_down": "feed_forward.w2",
         "attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj",
         "attn_output": "self_attn.o_proj", "attn_gate": "self_attn.gate_proj",
         "attn_q_norm": "self_attn.q_norm", "attn_k_norm": "self_attn.k_norm",
         "shortconv.in_proj": "conv.in_proj", "shortconv.out_proj": "conv.out_proj", "shortconv.conv": "conv.conv",
         "attn_norm": "operator_norm", "ffn_norm": "ffn_norm",
         "post_attention_norm": "post_operator_norm", "post_ffw_norm": "post_ffn_norm"}

def q4_0(t, dtype):
    cols, rows = (int(s) for s in t.shape)
    raw = np.asarray(t.data, np.uint8).reshape(rows, cols // 32, 18)
    d = raw[..., :2].copy().view(np.float16)[..., 0].astype(np.float32)
    lo, hi = raw[..., 2:] & 15, raw[..., 2:] >> 4                      # codes 0..15 and 16..31
    q = np.concatenate([lo, hi], -1)
    packed = (q[..., 0::2] | (q[..., 1::2] << 4)).astype(np.uint8)     # MLX order: code i at bit 4 * i
    w = packed.reshape(rows, cols // 2).copy().view(np.uint32)
    return mx.array(w), mx.array(d).astype(dtype), mx.array(-8.0 * d).astype(dtype)

def load(model_dir="models/LFM3-1.7B", gguf="models/gguf/LFM3-1.7B-QAD-Q4_0.gguf", dtype=mx.float16):
    lm = load_model(pathlib.Path(model_dir), lazy=True).language_model
    nn.quantize(lm, group_size=32, bits=4, class_predicate=lambda p, m: isinstance(m, nn.Linear))
    new, seen = [], set()
    for t in GGUFReader(gguf).tensors:
        if t.name in ("rope_freqs.weight",): continue                  # MLX computes these itself
        if t.name == "token_embd.weight":
            e = mx.array(dequantize(t.data, t.tensor_type)).astype(mx.float32)
            lm.model.embed_tokens = nn.QuantizedEmbedding(128000, 2048, group_size=64, bits=8)
            w, s, b = mx.quantize(e, group_size=64, bits=8); p = "model.embed_tokens"
            new += [(p + ".weight", w), (p + ".scales", s.astype(dtype)), (p + ".biases", b.astype(dtype))]; seen.add(p); continue
        if t.name == "output_norm.weight": p = "model.embedding_norm"
        else:
            _, i, rest = t.name.split(".", 2); p = f"model.layers.{i}.{NAMES[rest.removesuffix('.weight')]}"
        seen.add(p)
        if t.tensor_type.name == "Q4_0":
            w, s, b = q4_0(t, dtype); new += [(p + ".weight", w), (p + ".scales", s), (p + ".biases", b)]
        else:
            a = np.asarray(t.data, np.float32)
            new.append((p + ".weight", mx.array(a.reshape(2048, 7, 1) if p.endswith("conv.conv") else a).astype(dtype)))
    lm.load_weights(new, strict=True)                                  # strict: every parameter must be replaced
    mx.eval(lm.parameters())
    return lm
