"""LFM3-1.7B optimized MLX runtime: patches global attention (A2/A3 + Q8 KV), rollback conv/SWA caches,
chunked prefill, greedy decode, and exact lossless prompt-lookup speculative decoding (M=8 verify).
"""

from __future__ import annotations

import time
import types
from dataclasses import dataclass
from typing import Any

import mlx.core as mx

from engine.cache import (
    FixedGlobalKVCache,
    RollbackConvCache,
    RollbackSWACache,
    rollback_hybrid_cache,
)
from engine.kernels_attn import get_attn_kernels
from engine.prompt import read_chunk


def patch_model(lm: Any) -> Any:
    """Attach our custom A2/A3 + Q8 global attention path and rollback-aware ShortConv hook.

    Patches the MLX LFM3 Attention and ShortConv classes once (Python calls `__call__` on the class,
    not the instance). Falls straight through to stock behavior when standard MLX caches are passed,
    and activates our custom kernels whenever FixedGlobalKVCache / RollbackConvCache are passed.
    """
    from mlx_vlm.models.lfm2.language import ShortConv
    from mlx_vlm.models.lfm3.language import Attention

    if not getattr(Attention, "_lfm3_serve_patched", False):
        orig_attn_call = Attention.__call__

        def _global_attn_call(self, x, mask=None, cache=None, position_ids=None, sliding_window=None):
            if not isinstance(cache, FixedGlobalKVCache):
                return orig_attn_call(self, x, mask=mask, cache=cache, position_ids=position_ids, sliding_window=sliding_window)
            batch, length, _ = x.shape
            q = self.q_norm(self.q_proj(x).reshape(batch, length, self.n_heads, self.head_dim))
            k = self.k_norm(self.k_proj(x).reshape(batch, length, self.n_kv_heads, self.head_dim))
            v = self.v_proj(x).reshape(batch, length, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)

            offset = cache.offset
            q = self.rope(q.transpose(0, 2, 1, 3), offset, position_ids)
            k = self.rope(k.transpose(0, 2, 1, 3), offset, position_ids)

            cache.append(k, v)
            out = cache.attend(q, scale=self.scale, mask=mask)
            out = out.transpose(0, 2, 1, 3)
            out = out * mx.sigmoid(self.gate_proj(x))[..., None]
            return self.o_proj(out.reshape(batch, length, -1))

        Attention.__call__ = _global_attn_call
        Attention._lfm3_serve_patched = True

    if not getattr(ShortConv, "_lfm3_serve_patched", False):
        orig_conv_proj = ShortConv._convolve_projected

        def _conv_projected(self, BCx, mask, cache, gdn_sink):
            if not isinstance(cache, RollbackConvCache):
                return orig_conv_proj(self, BCx, mask, cache, gdn_sink)
            B, C, x = mx.split(BCx, 3, axis=-1)
            Bx = B * x
            if mask is not None:
                Bx = mx.where(mask[..., None], Bx, 0)
            if cache[0] is None:
                state = mx.zeros((Bx.shape[0], self.L_cache - 1, self.args.hidden_size), dtype=Bx.dtype)
            else:
                state = cache[0]
            Bx_cat = mx.concatenate([state, Bx], axis=1)
            n_keep = self.L_cache - 1
            cache.record_bx(Bx_cat)
            cache[0] = Bx_cat[:, -n_keep:, :]
            cache.advance(x.shape[1])
            conv_out = self.conv(Bx_cat)
            return C * conv_out

        ShortConv._convolve_projected = _conv_projected
        ShortConv._lfm3_serve_patched = True

    return lm


def make_hybrid_cache(lm: Any, capacity: int, kv_bits: int = 8, dtype=mx.float16) -> list:
    """Create a 24-layer fixed-capacity hybrid cache for `lm`."""
    kernels = get_attn_kernels()
    window = lm.config.sliding_window
    l_cache = lm.config.conv_L_cache
    cache = []
    for layer in lm.layers:
        if layer.layer_type == "full_attention":
            cache.append(FixedGlobalKVCache(capacity=capacity, kv_bits=kv_bits, dtype=dtype, kernels=kernels))
        elif layer.layer_type == "sliding_attention":
            cache.append(RollbackSWACache(window_size=window))
        else:
            cache.append(RollbackConvCache(l_cache=l_cache))
    return cache


class PromptLookupDrafter:
    """O(1) hash-indexed n-gram lookup over prompt + generated history (n=4, 3, 2 fallback).

    Returns up to `max_draft` (default 7, so verify batch M = 8!) continuation tokens.
    """

    def __init__(self, initial_tokens: list[int], max_draft: int = 7, ngram_orders: tuple[int, ...] = (4, 3, 2)) -> None:
        self.tokens: list[int] = []
        self.max_draft = max_draft
        self.orders = ngram_orders
        # Map n-gram tuple -> list of ending positions (we keep the most recent occurrence!)
        self._index: dict[int, dict[tuple[int, ...], int]] = {n: {} for n in self.orders}
        self.extend(initial_tokens)

    def extend(self, new_tokens: list[int]) -> None:
        for tok in new_tokens:
            pos = len(self.tokens)
            self.tokens.append(int(tok))
            # Register n-grams ending at `pos - 1` so their continuation starts at `pos`!
            # Wait: registering n-grams ending at `pos - 1` guarantees at least 1 continuation token exists!
            for n in self.orders:
                if pos >= n:
                    key = tuple(self.tokens[pos - n : pos])
                    self._index[n][key] = pos  # next token after this n-gram starts at `pos`

    def propose(self) -> list[int]:
        L = len(self.tokens)
        for n in self.orders:
            if L < n:
                continue
            key = tuple(self.tokens[L - n : L])
            start = self._index[n].get(key)
            # Ensure start < L (a genuine prior occurrence with continuation tokens!)
            if start is not None and start < L:
                end = min(L, start + self.max_draft)
                if end > start:
                    return self.tokens[start:end]
        return []


@dataclass
class GenerateStats:
    tokens: list[int]
    prefill_sec: float
    decode_sec: float
    tok_per_sec: float
    total_generated: int
    verify_steps: int
    single_steps: int
    total_drafted: int
    total_accepted_drafts: int

    @property
    def accept_rate(self) -> float:
        return (self.total_accepted_drafts / self.total_drafted) if self.total_drafted > 0 else 0.0

    @property
    def mean_tokens_per_step(self) -> float:
        steps = self.verify_steps + self.single_steps
        return (self.total_generated / steps) if steps > 0 else 0.0


def _logits_last(lm: Any, x: mx.array, cache: list) -> mx.array:
    h = lm.model(x, cache)[:, -1:, :]
    return lm.model.embed_tokens.as_linear(h)


def _logits_all(lm: Any, x: mx.array, cache: list) -> mx.array:
    h = lm.model(x, cache)
    return lm.model.embed_tokens.as_linear(h)


def generate_greedy(
    lm: Any,
    prompt_ids: list[int],
    *,
    max_new_tokens: int = 128,
    kv_bits: int = 8,
    chunk_size: int = 2048,
    speculative: bool = False,
    max_draft: int = 7,
    min_draft_len: int = 2,
    eos_token_ids: set[int] | None = None,
    capacity: int | None = None,
    dtype=mx.float16,
    reader: Any = None,
    on_tokens: Any = None,
) -> GenerateStats:
    """Chunked prefill + greedy decode (standard A2 or lossless prompt-lookup A3 M<=8 verify)."""
    patch_model(lm)
    cap = capacity if capacity is not None else (len(prompt_ids) + max_new_tokens + 64)
    cache = make_hybrid_cache(lm, capacity=cap, kv_bits=kv_bits, dtype=dtype)
    if eos_token_ids is None:
        eos = lm.config.eos_token_id
        eos_token_ids = {eos} if isinstance(eos, int) else set(eos or ())

    # 1. Chunked prefill (skips dead L22 attention/MLP & L23 via engine/prompt.read_chunk)
    t0 = time.perf_counter()
    p_arr = mx.array(prompt_ids, dtype=mx.int32)[None]
    n_p = len(prompt_ids)
    last_logits = None
    if reader is not None:                                     # reader(ids, cache) -> last hidden state, e.g. SplitReader.read
        last_logits = lm.model.embed_tokens.as_linear(reader(prompt_ids, cache))
        mx.eval(last_logits)
    for s in range(0, n_p if reader is None else 0, chunk_size):
        e = min(s + chunk_size, n_p)
        h_last = read_chunk(lm, p_arr[:, s:e], cache)
        if e == n_p:
            last_logits = lm.model.embed_tokens.as_linear(h_last)
            mx.eval(last_logits, *[c.state for c in cache if c.state])
        else:
            mx.eval(*[c.state for c in cache if c.state])
    mx.synchronize()
    prefill_s = time.perf_counter() - t0

    first_tok = int(mx.argmax(last_logits[0, 0], axis=-1).item())
    generated: list[int] = [first_tok]
    emit = on_tokens or (lambda toks: None)
    emit([first_tok])
    if first_tok in eos_token_ids or max_new_tokens <= 1:
        return GenerateStats(generated, prefill_s, 0.0, 0.0, len(generated), 0, 1, 0, 0)

    drafter = PromptLookupDrafter(prompt_ids + [first_tok], max_draft=max_draft) if speculative else None

    verify_steps = 0
    single_steps = 0
    total_drafted = 0
    total_accepted_drafts = 0

    t_dec0 = time.perf_counter()
    cur_tok = first_tok

    while len(generated) < max_new_tokens:
        rem = max_new_tokens - len(generated)
        draft: list[int] = []
        if drafter is not None and rem >= 2:
            prop = drafter.propose()
            if len(prop) >= min_draft_len:
                draft = prop[: min(max_draft, rem - 1)]

        if not draft:
            # Standard 1-token A2 step
            x = mx.array([[cur_tok]], dtype=mx.int32)
            logits = _logits_last(lm, x, cache)
            nxt = int(mx.argmax(logits[0, 0], axis=-1).item())
            single_steps += 1
            generated.append(nxt)
            emit([nxt])
            if drafter is not None:
                drafter.extend([nxt])
            cur_tok = nxt
            if nxt in eos_token_ids:
                break
        else:
            # Speculative verify pass: feed [cur_tok] + draft (length M = 1 + g <= 8) via A3!
            prev_offset = cache[2].offset  # global layer 2 offset before this verify step
            seq = [cur_tok] + draft
            x = mx.array([seq], dtype=mx.int32)
            logits = _logits_all(lm, x, cache)  # (1, 1 + g, vocab)
            preds = mx.argmax(logits[0], axis=-1).tolist()

            verify_steps += 1
            total_drafted += len(draft)

            # Exact greedy acceptance:
            # preds[0] is the target prediction after `cur_tok` -> compare with draft[0]
            # preds[i] is the target prediction after `draft[i-1]` -> compare with draft[i]
            n_match = 0
            hit_eos = False
            accepted_new: list[int] = []
            for i, d_tok in enumerate(draft):
                t_tok = int(preds[i])
                accepted_new.append(t_tok)
                if t_tok in eos_token_ids:
                    # We matched or diverged onto EOS; cache only needs up to cur_tok + i previous draft tokens
                    if t_tok == d_tok:
                        n_match += 1
                    hit_eos = True
                    break
                if t_tok == d_tok:
                    n_match += 1
                else:
                    # Diverged at draft[i]: t_tok is the true token replacing draft[i]; stop!
                    break
            else:
                # All `len(draft)` draft tokens matched! Also take the bonus token `preds[len(draft)]`!
                bonus = int(preds[len(draft)])
                accepted_new.append(bonus)
                if bonus in eos_token_ids:
                    hit_eos = True

            total_accepted_drafts += n_match
            # How many input tokens in `seq` (out of `1 + len(draft)`) were ACTUALLY consumed into cache?
            # If n_match < len(draft): input tokens consumed = cur_tok + draft[0..n_match-1] = 1 + n_match,
            #   and `accepted_new[-1]` is the next `cur_tok` (NOT yet fed into the model!).
            # If all matched (n_match == len(draft)): ALL `1 + len(draft)` input tokens were valid & consumed,
            #   and `bonus` is the next `cur_tok` (NOT yet fed into the model!).
            # In BOTH cases, exact consumed input count = `1 + n_match`!
            n_consumed = 1 + n_match
            if n_consumed < len(seq):
                rollback_hybrid_cache(cache, prev_offset=prev_offset, n_accepted=n_consumed)

            generated.extend(accepted_new[:rem])
            emit(accepted_new[:rem])
            if drafter is not None:
                drafter.extend(accepted_new[:rem])
            cur_tok = accepted_new[-1]
            if hit_eos or len(generated) >= max_new_tokens:
                break

    mx.synchronize()
    decode_s = time.perf_counter() - t_dec0
    # Exclude the first token (produced by prefill) for pure decode tok/s
    dec_toks = max(0, len(generated) - 1)
    tps = (dec_toks / decode_s) if decode_s > 0 else 0.0
    return GenerateStats(
        tokens=generated,
        prefill_sec=prefill_s,
        decode_sec=decode_s,
        tok_per_sec=tps,
        total_generated=len(generated),
        verify_steps=verify_steps,
        single_steps=single_steps,
        total_drafted=total_drafted,
        total_accepted_drafts=total_accepted_drafts,
    )
