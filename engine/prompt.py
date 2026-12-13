"""Read a prompt into the cache without computing anything that nobody uses.

Reading a prompt only has to leave behind the caches and the last token's output.
After the last global layer (22) only one short conv follows, and it looks back 7
tokens. So layer 22 needs keys and values for every token, but its attention, its MLP
and layer 23 only for the last few. That is 1/6 of all global attention, and exact.
"""
import mlx.core as mx

KEEP = 8                                                       # 7 tokens are needed. 8 fits kernel A3

def read_chunk(lm, ids, cache, keep=KEEP):
    """Add one chunk of tokens (1, L) to the cache. Returns the last token's final hidden state."""
    model, L = lm.model, ids.shape[1]
    last = max(i for i, l in enumerate(model.layers) if l.layer_type == "full_attention")
    assert sum(6 for l in model.layers[last + 1:]) + 1 < keep and all(l.layer_type == "conv" for l in model.layers[last + 1:])
    if L <= keep: return model(ids, cache)[:, -1:]
    h = model.embed_tokens(ids)
    for l, c in zip(model.layers[:last], cache[:last]):
        mask = None if l.layer_type == "conv" else c.make_mask(L, return_array=False, window_size=256 if l.layer_type == "sliding_attention" else None)
        h = l(h, mask, c)
    l, c = model.layers[last], cache[last]; a = l.self_attn; z = l.operator_norm(h); start = c.offset
    k = a.k_norm(a.k_proj(z).reshape(1, L, a.n_kv_heads, a.head_dim)).transpose(0, 2, 1, 3)
    v = a.v_proj(z).reshape(1, L, a.n_kv_heads, a.head_dim).transpose(0, 2, 1, 3)
    c.append(a.rope(k, start), v)
    z, h = z[:, -keep:], h[:, -keep:]
    q = a.q_norm(a.q_proj(z).reshape(1, keep, a.n_heads, a.head_dim)).transpose(0, 2, 1, 3)
    o = c.attend(a.rope(q, start + L - keep), scale=a.scale).transpose(0, 2, 1, 3) * mx.sigmoid(a.gate_proj(z))[..., None]
    h = h + l.post_operator_norm(a.o_proj(o.reshape(1, keep, -1)))
    h = h + l.post_ffn_norm(l.feed_forward(l.ffn_norm(h)))
    # The conv's old state is not next to these tokens, so its first outputs are wrong. The last one and the new state are right.
    for l, c in zip(model.layers[last + 1:], cache[last + 1:]):
        c.offset += L - keep; h = l(h, None, c)
    return model.embedding_norm(h[:, -1:])
