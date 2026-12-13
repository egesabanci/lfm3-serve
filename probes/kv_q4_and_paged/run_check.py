#!/usr/bin/env python3
"""One-shot (<60s) quality check for 4-bit KV cache + paged sparse decode on self-generated tokens.

Tests on ~8,192 tokens of real text (LFM3 technical report prose + real Python/Metal code):
  1. End-to-end cache simulation in plain MLX with QAD-Q4_0 weights (FP16 math):
       - FP16  (16-bit reference, 3.22 GB @ 262K)
       - Q8    (group-32 symmetric int8 K & V, 1.71 GB @ 262K)
       - K4_V8 (KIVI asym 4-bit K per-channel B=32 + Q8 V, 1.36 GB @ 262K)
       - K8_V4 (Q8 K + asym 4-bit V per-token g=32, 1.36 GB @ 262K)
       - K4_V4 (KIVI asym 4-bit K per-channel B=32 + asym 4-bit V per-token g=32, 1.01 GB @ 262K)
     Evaluates top-1 match, KL(p16 || pq), and max logit diff on the LAST 512 positions (7680..8191).
  2. Paged sparse decode check (part c):
     Right off the already-prefilled 8,192-token FP16 cache, appends a multi-step question about
     the text and generates 100 tokens (including <think> reasoning). On every generated token,
     logs exact attention weight captured by the best 10% of pages (P=32 and P=16) in all 6 global
     layers (focusing on L06, L10, L14, L22): oracle per-head, oracle per-KV-group, and Quest
     nope_only per-KV-group.

Run via: co-lead-notes/gpu.sh "Neon, kv_q4_and_paged" -- .venv-mlx/bin/python probes/kv_q4_and_paged/run_check.py
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import subprocess
import sys
import time

import mlx.core as mx
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from engine.weights import load

GLOBAL_LAYERS = [2, 6, 10, 14, 18, 22]
NOPE_IDX = mx.array(list(range(32, 64)) + list(range(96, 128)), dtype=mx.int32)


# ---------------------------------------------------------------------------
# Plain-MLX fake-quantization helpers (exact match to target Metal layouts)
# ---------------------------------------------------------------------------

def fake_q8_per_token(x: mx.array, group: int = 32) -> mx.array:
    """Symmetric 8-bit quantization along head_dim in groups of 32 with fp16 scale."""
    B, H, L, D = x.shape
    xr = x.astype(mx.float32).reshape(B, H, L, D // group, group)
    amax = mx.max(mx.abs(xr), axis=-1, keepdims=True)
    scale = (amax / 127.0).astype(mx.float16)
    s32 = scale.astype(mx.float32)
    inv = mx.where(s32 > 1e-7, 1.0 / s32, 0.0)
    q = mx.clip(mx.round(xr * inv), -127.0, 127.0)
    return (q * s32).reshape(B, H, L, D).astype(x.dtype)


def fake_q4_k_per_channel(k: mx.array, block: int = 32) -> mx.array:
    """KIVI asymmetric 4-bit K quantization per-channel across `block` tokens (fp16 min & scale)."""
    B, H, L, D = k.shape
    n_full = (L // block) * block
    out_parts = []
    if n_full > 0:
        kf = k[:, :, :n_full, :].astype(mx.float32).reshape(B, H, n_full // block, block, D)
        k_min = mx.min(kf, axis=3, keepdims=True).astype(mx.float16)
        k_max = mx.max(kf, axis=3, keepdims=True)
        min32 = k_min.astype(mx.float32)
        scale = ((k_max - min32) / 15.0).astype(mx.float16)
        s32 = scale.astype(mx.float32)
        inv = mx.where(s32 > 1e-7, 1.0 / s32, 0.0)
        q = mx.clip(mx.round((kf - min32) * inv), 0.0, 15.0)
        out_parts.append((min32 + q * s32).reshape(B, H, n_full, D).astype(k.dtype))
    if n_full < L:
        # KIVI keeps <block residual tokens in FP16
        out_parts.append(k[:, :, n_full:, :])
    return out_parts[0] if len(out_parts) == 1 else mx.concatenate(out_parts, axis=2)


def fake_q4_v_per_token(v: mx.array, group: int = 32) -> mx.array:
    """Asymmetric 4-bit V quantization per-token across groups of `group` channels (fp16 min & scale)."""
    B, H, L, D = v.shape
    vr = v.astype(mx.float32).reshape(B, H, L, D // group, group)
    v_min = mx.min(vr, axis=-1, keepdims=True).astype(mx.float16)
    v_max = mx.max(vr, axis=-1, keepdims=True)
    min32 = v_min.astype(mx.float32)
    scale = ((v_max - min32) / 15.0).astype(mx.float16)
    s32 = scale.astype(mx.float32)
    inv = mx.where(s32 > 1e-7, 1.0 / s32, 0.0)
    q = mx.clip(mx.round((vr - min32) * inv), 0.0, 15.0)
    return (min32 + q * s32).reshape(B, H, L, D).astype(v.dtype)


def quantize_kv(k: mx.array, v: mx.array, k_mode: str, v_mode: str) -> tuple[mx.array, mx.array]:
    if k_mode == "q8":
        k = fake_q8_per_token(k, 32)
    elif k_mode == "q4":
        k = fake_q4_k_per_channel(k, 32)
    if v_mode == "q8":
        v = fake_q8_per_token(v, 32)
    elif v_mode == "q4":
        v = fake_q4_v_per_token(v, 32)
    return k, v


# ---------------------------------------------------------------------------
# Build real 8,192-token document (prose + code) + follow-up reasoning query
# ---------------------------------------------------------------------------

def build_real_8k_tokens(tok, target_len: int = 8192) -> tuple[list[int], list[int]]:
    paper_raw = (ROOT / "co-lead-notes/ref/paper.txt").read_bytes().decode("utf-8", errors="ignore")
    paper_clean = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", paper_raw)
    code_a = (ROOT / "co-lead-notes/ref/modeling_lfm3.py").read_text(errors="ignore")
    code_b = (ROOT / "engine/cache.py").read_text(errors="ignore")

    header = "<|im_start|>user\nHere are technical excerpts from the LFM3 report and reference code. Study them carefully.\n\n=== PART 1: TECHNICAL REPORT ===\n"
    mid = "\n\n=== PART 2: MODELING & CACHE CODE ===\n"
    p_hdr = tok.encode(header, add_special_tokens=False)
    p_paper = tok.encode(paper_clean[:32000], add_special_tokens=False)
    p_mid = tok.encode(mid, add_special_tokens=False)
    p_code = tok.encode(code_a + "\n\n" + code_b, add_special_tokens=False)

    half = (target_len - len(p_hdr) - len(p_mid)) // 2
    doc_ids = p_hdr + p_paper[:half] + p_mid + p_code[: (target_len - len(p_hdr) - len(p_mid) - half)]
    assert len(doc_ids) == target_len, f"Expected {target_len} tokens, got {len(doc_ids)}"

    question = (
        "\n\n=== QUESTION ===\n"
        "Based on both parts above: (1) explain how LFM3's global attention layers differ from its sliding-window layers "
        "in terms of RoPE, gating, and cache layout, and (2) compute the exact KV cache memory ratio between FP16 and Q8 "
        "(group size 32 with fp16 scales) at 262,144 tokens. Think step by step.\n"
        "<|im_end|>\n<|im_start|>assistant\n<think>\n"
    )
    q_ids = tok.encode(question, add_special_tokens=False)
    return doc_ids, q_ids


# ---------------------------------------------------------------------------
# Attention hook: supports (a) KV fake-quant simulation & (b) decode page logging
# ---------------------------------------------------------------------------

class ProbeState:
    def __init__(self) -> None:
        self.k_mode: str = "fp16"
        self.v_mode: str = "fp16"
        self.log_pages: bool = False
        self.layer_idx_map: dict[int, int] = {}
        self.step_records: list[dict[int, dict]] = []
        self._cur_step: dict[int, dict] = {}
        # Precomputed page stats cache for Quest nope_only (invalidated when n_pages grows)
        self._page_cache: dict[tuple[int, int], tuple[int, mx.array, mx.array]] = {}

    def start_step(self) -> None:
        self._cur_step = {}

    def end_step(self) -> None:
        self.step_records.append(self._cur_step)
        self._cur_step = {}

    def clear_page_cache(self) -> None:
        self._page_cache.clear()


def _page_metrics(
    q: mx.array,      # (1, 16, 1, 128)
    k: mx.array,      # (1, 4, n, 128)
    scale: float,
    layer_id: int,
    state: ProbeState,
    page_sizes: tuple[int, ...] = (32, 16),
) -> dict:
    """Exact attention mass captured by best 10% of pages (oracle per-head, oracle per-KV-group, Quest nope_only)."""
    n = int(k.shape[2])
    q4 = q[0].reshape(4, 4, 1, 128).astype(mx.float32)       # (kv=4, g=4, 1, 128)
    k4 = k[0].astype(mx.float32)                             # (kv=4, n, 128)
    scores = mx.matmul(q4, k4.transpose(0, 2, 1)[:, None, :, :]).squeeze(2) * scale  # (4, 4, n)
    w = mx.softmax(scores, axis=-1)                          # (4, 4, n)

    res = {}
    for P in page_sizes:
        n_full_pages = n // P
        rem = n - n_full_pages * P
        n_pages = n_full_pages + (1 if rem > 0 else 0)
        k_budget = max(1, int(round(0.10 * n_pages)))

        # Aggregate attention weight per page: (4, 4, n_pages)
        w_full = w[:, :, : n_full_pages * P].reshape(4, 4, n_full_pages, P).sum(axis=-1)
        if rem > 0:
            w_rem = w[:, :, n_full_pages * P :].sum(axis=-1, keepdims=True)
            w_page = mx.concatenate([w_full, w_rem], axis=-1)
        else:
            w_page = w_full

        # 1. Oracle top-10% per head
        w_sorted_h = mx.sort(w_page, axis=-1)
        oracle_head = float(w_sorted_h[:, :, -k_budget:].sum(axis=-1).mean().item())

        # 2. Oracle top-10% per KV-group (4 Q heads share 1 page list)
        g_mass = w_page.mean(axis=1)  # (4, n_pages)
        g_top_idx = mx.argsort(g_mass, axis=-1)[:, -k_budget:]  # (4, k_budget)
        # Gather across all 4 Q heads in each KV group
        gathered_og = mx.take_along_axis(w_page, mx.broadcast_to(g_top_idx[:, None, :], (4, 4, k_budget)), axis=-1)
        oracle_kvgroup = float(gathered_og.sum(axis=-1).mean().item())

        # 3. Quest nope_only (64 unrotated dims) per KV-group (always keep latest page + top k_budget-1)
        cache_key = (layer_id, P)
        cached = state._page_cache.get(cache_key)
        if cached is None or cached[0] != n_full_pages:
            k_nope = k4[:, : n_full_pages * P, :][:, :, NOPE_IDX].reshape(4, n_full_pages, P, 64)
            p_min = mx.min(k_nope, axis=2)  # (4, n_full_pages, 64)
            p_max = mx.max(k_nope, axis=2)  # (4, n_full_pages, 64)
            mx.eval(p_min, p_max)
            state._page_cache[cache_key] = (n_full_pages, p_min, p_max)
        else:
            _, p_min, p_max = cached

        q_nope = q4[:, :, 0, :][:, :, NOPE_IDX]  # (4, 4, 64)
        # Quest upper bound: sum_d max(q_d * min_d, q_d * max_d)
        # shapes: q_nope (4, 4, 1, 64), p_min/max (4, 1, n_full_pages, 64)
        b_lo = q_nope[:, :, None, :] * p_min[:, None, :, :]
        b_hi = q_nope[:, :, None, :] * p_max[:, None, :, :]
        bound = mx.maximum(b_lo, b_hi).sum(axis=-1)          # (4, 4, n_full_pages)
        group_bound = mx.max(bound, axis=1)                  # (4, n_full_pages)

        if rem > 0:
            # Always keep the latest partial page (n_pages - 1), pick top (k_budget - 1) from full pages
            k_sel = max(0, k_budget - 1)
            q_top = mx.argsort(group_bound, axis=-1)[:, -k_sel:] if k_sel > 0 else mx.zeros((4, 0), dtype=mx.int32)
            last_idx = mx.full((4, 1), n_pages - 1, dtype=mx.int32)
            sel_idx = mx.concatenate([q_top, last_idx], axis=-1) if k_sel > 0 else last_idx
        else:
            # Always keep last full page + top (k_budget - 1) from earlier pages
            k_sel = max(0, k_budget - 1)
            if k_sel > 0 and n_full_pages > 1:
                q_top = mx.argsort(group_bound[:, :-1], axis=-1)[:, -k_sel:]
                last_idx = mx.full((4, 1), n_full_pages - 1, dtype=mx.int32)
                sel_idx = mx.concatenate([q_top, last_idx], axis=-1)
            else:
                sel_idx = mx.full((4, 1), n_full_pages - 1, dtype=mx.int32)

        gathered_q = mx.take_along_axis(w_page, mx.broadcast_to(sel_idx[:, None, :], (4, 4, int(sel_idx.shape[-1]))), axis=-1)
        quest_kvgroup = float(gathered_q.sum(axis=-1).mean().item())

        res[f"P{P}"] = {
            "oracle_head": oracle_head,
            "oracle_kvgroup": oracle_kvgroup,
            "quest_nope_kvgroup": quest_kvgroup,
        }
    return res


def install_probe_hook(lm, state: ProbeState) -> None:
    from mlx_vlm.models.lfm3.language import Attention

    for idx, layer in enumerate(lm.layers):
        if layer.layer_type == "full_attention":
            state.layer_idx_map[id(layer.self_attn)] = idx

    orig_call = Attention.__call__

    def _probed_attn_call(self, x, mask=None, cache=None, position_ids=None, sliding_window=None):
        lid = state.layer_idx_map.get(id(self))
        if lid is None:
            return orig_call(self, x, mask=mask, cache=cache, position_ids=position_ids, sliding_window=sliding_window)

        batch, length, _ = x.shape
        q = self.q_norm(self.q_proj(x).reshape(batch, length, self.n_heads, self.head_dim))
        k = self.k_norm(self.k_proj(x).reshape(batch, length, self.n_kv_heads, self.head_dim))
        v = self.v_proj(x).reshape(batch, length, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)

        offset = cache.offset if cache is not None else 0
        q = self.rope(q.transpose(0, 2, 1, 3), offset, position_ids)
        k = self.rope(k.transpose(0, 2, 1, 3), offset, position_ids)

        if state.k_mode != "fp16" or state.v_mode != "fp16":
            k, v = quantize_kv(k, v, state.k_mode, state.v_mode)

        if cache is not None:
            k, v = cache.update_and_fetch(k, v)

        if state.log_pages and length == 1:
            state._cur_step[lid] = _page_metrics(q, k, self.scale, lid, state)

        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        out = out.transpose(0, 2, 1, 3)
        out = out * mx.sigmoid(self.gate_proj(x))[..., None]
        return self.o_proj(out.reshape(batch, length, -1))

    Attention.__call__ = _probed_attn_call


# ---------------------------------------------------------------------------
# Run 8K prefill for a KV mode, return last-512 logits (and optionally cache)
# ---------------------------------------------------------------------------

def run_8k_eval(lm, doc_mx: mx.array, state: ProbeState, k_mode: str, v_mode: str, chunk: int = 2048, tail: int = 512, keep_cache: bool = False):
    state.k_mode = k_mode
    state.v_mode = v_mode
    state.log_pages = False
    cache = lm.make_cache()
    n = int(doc_mx.shape[1])
    t0 = time.perf_counter()
    last_h = None
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        h = lm.model(doc_mx[:, s:e], cache)
        if e == n:
            last_h = h[:, -tail:, :]
            mx.eval(last_h, *[c.state for c in cache if c.state])
        else:
            mx.eval(*[c.state for c in cache if c.state])
    logits = np.array(lm.model.embed_tokens.as_linear(last_h)[0].astype(mx.float32))
    mx.synchronize()
    dt = time.perf_counter() - t0
    if not keep_cache:
        del cache
        mx.clear_cache()
        return logits, dt, None
    return logits, dt, cache


def compare_logits(l_ref: np.ndarray, l_cand: np.ndarray) -> dict:
    top1 = float((l_ref.argmax(-1) == l_cand.argmax(-1)).mean())
    r = l_ref - l_ref.max(-1, keepdims=True)
    c = l_cand - l_cand.max(-1, keepdims=True)
    p = np.exp(r); p /= p.sum(-1, keepdims=True)
    log_p = r - np.log(np.exp(r).sum(-1, keepdims=True))
    log_q = c - np.log(np.exp(c).sum(-1, keepdims=True))
    kl = float((p * (log_p - log_q)).sum(-1).mean())
    max_diff = float(np.abs(l_ref - l_cand).max())
    return {
        "top1_match": round(top1, 4),
        "kl_vs_fp16": round(kl, 6),
        "max_logit_diff": round(max_diff, 4),
        "pass_bar": bool(top1 >= 0.99 and kl < 5e-3),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--tail", type=int, default=512)
    ap.add_argument("--gen", type=int, default=100)
    ap.add_argument("--out", type=str, default="co-lead-notes/kv-q4-and-paged.json")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    swap = lambda: subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout.split()[5]
    swap0 = swap()
    t_all = time.perf_counter()

    tok = AutoTokenizer.from_pretrained(str(ROOT / "models/LFM3-1.7B"), trust_remote_code=True)
    lm = load(dtype=mx.float16)
    state = ProbeState()
    install_probe_hook(lm, state)

    doc_ids, q_ids = build_real_8k_tokens(tok, target_len=args.ctx)
    doc_mx = mx.array(doc_ids, dtype=mx.int32)[None]
    q_mx = mx.array(q_ids, dtype=mx.int32)[None]

    # 1. FP16 reference (keep cache so we immediately run part (c) on it!)
    print(f"[1/6] Running FP16 reference on {args.ctx} real tokens (tail={args.tail}) ...", flush=True)
    l_fp16, dt_fp16, fp16_cache = run_8k_eval(lm, doc_mx, state, "fp16", "fp16", tail=args.tail, keep_cache=True)
    print(f"  FP16 prefill: {dt_fp16:.2f}s", flush=True)

    # 2. Part (c): append question + generate 100 self-written tokens (with <think>) and log top-10% page weights!
    print(f"[2/6] Part (c): generating {args.gen} self-written tokens (thinking included) at depth {args.ctx} ...", flush=True)
    t_c = time.perf_counter()
    state.k_mode = "fp16"
    state.v_mode = "fp16"
    state.log_pages = False
    state.clear_page_cache()
    hq = lm.model(q_mx, fp16_cache)[:, -1:, :]
    nxt = int(mx.argmax(lm.model.embed_tokens.as_linear(hq)[0, 0], axis=-1).item())
    gen_ids = [nxt]
    eos_id = lm.config.eos_token_id
    eos_set = {eos_id} if isinstance(eos_id, int) else set(eos_id or ())
    think_close_id = tok.encode("</think>", add_special_tokens=False)
    think_close_tok = think_close_id[0] if len(think_close_id) == 1 else -1

    state.log_pages = True
    in_think = True
    step_phase = []
    for _ in range(args.gen - 1):
        if nxt in eos_set:
            break
        state.start_step()
        h = lm.model(mx.array([[nxt]], dtype=mx.int32), fp16_cache)
        nxt = int(mx.argmax(lm.model.embed_tokens.as_linear(h)[0, 0], axis=-1).item())
        state.end_step()
        step_phase.append("think" if in_think else "answer")
        gen_ids.append(nxt)
        if nxt == think_close_tok:
            in_think = False

    state.log_pages = False
    del fp16_cache
    mx.clear_cache()
    dt_c = time.perf_counter() - t_c
    gen_text = tok.decode(gen_ids, skip_special_tokens=False)
    n_think = sum(1 for p in step_phase if p == "think")
    n_ans = sum(1 for p in step_phase if p == "answer")
    print(f"  Generated {len(gen_ids)} tokens ({n_think} think, {n_ans} answer) in {dt_c:.2f}s", flush=True)
    print(f"  Preview: {gen_text[:220]!r}", flush=True)

    # Summarize paged decode metrics per global layer
    paged_summary = {"n_steps": len(state.step_records), "n_think": n_think, "n_answer": n_ans, "layers": {}}
    for lid in GLOBAL_LAYERS:
        layer_out = {}
        for ps in ("P32", "P16"):
            for metric in ("oracle_head", "oracle_kvgroup", "quest_nope_kvgroup"):
                vals = [rec[lid][ps][metric] for rec in state.step_records]
                t_vals = [rec[lid][ps][metric] for rec, ph in zip(state.step_records, step_phase) if ph == "think"]
                a_vals = [rec[lid][ps][metric] for rec, ph in zip(state.step_records, step_phase) if ph == "answer"]
                layer_out[f"{ps}_{metric}"] = {
                    "all": round(float(np.mean(vals)), 4),
                    "p10_worst": round(float(np.percentile(vals, 10)), 4),
                    "think": round(float(np.mean(t_vals)), 4) if t_vals else None,
                    "answer": round(float(np.mean(a_vals)), 4) if a_vals else None,
                }
        paged_summary["layers"][f"L{lid:02d}"] = layer_out
        print(
            f"  L{lid:02d} (P=32 top-10%): oracle_head={layer_out['P32_oracle_head']['all']:.3f}  "
            f"oracle_kvg={layer_out['P32_oracle_kvgroup']['all']:.3f}  "
            f"quest_nope_kvg={layer_out['P32_quest_nope_kvgroup']['all']:.3f}  "
            f"(P=16 quest={layer_out['P16_quest_nope_kvgroup']['all']:.3f})",
            flush=True,
        )

    # 3. Evaluate all 4 quantized KV configs on the exact same 8,192 real tokens!
    # Bytes @ 262K (6L x 4 KVH x 262144 x 128 = 805,306,368 elems per K or V):
    #   Q8: 1.0625 B/elem (0.8556 GB each), Q4 asym B=32 / g=32: 0.625 B/elem (0.5033 GB each)
    configs = [
        ("Q8",    "q8", "q8", 1.711),
        ("K4_V8", "q4", "q8", 1.359),
        ("K8_V4", "q8", "q4", 1.359),
        ("K4_V4", "q4", "q4", 1.007),
    ]
    kv_results = {}
    for idx, (name, km, vm, gb_262k) in enumerate(configs, start=3):
        print(f"[{idx}/6] Running {name} (K={km}, V={vm}, {gb_262k:.2f} GB @ 262K) ...", flush=True)
        l_q, dt_q, _ = run_8k_eval(lm, doc_mx, state, km, vm, tail=args.tail, keep_cache=False)
        m = compare_logits(l_fp16, l_q)
        m["kv_gb_262k"] = gb_262k
        m["eval_sec"] = round(dt_q, 2)
        kv_results[name] = m
        status = "PASS" if m["pass_bar"] else "FAIL"
        print(
            f"  {name:5s} [{status}] | top1={100*m['top1_match']:.2f}% | KL={m['kl_vs_fp16']:.6f} | "
            f"max_diff={m['max_logit_diff']:.4f} | {dt_q:.2f}s",
            flush=True,
        )

    elapsed = round(time.perf_counter() - t_all, 2)
    report = {
        "ctx": args.ctx,
        "tail_positions": args.tail,
        "bar": {"top1_min": 0.99, "kl_max": 5e-3},
        "kv_quant": kv_results,
        "paged_decode_c": paged_summary,
        "generated_preview": gen_text[:500],
        "peak_gb": round(mx.get_peak_memory() / 1e9, 2),
        "swap": [swap0, swap()],
        "elapsed_sec": elapsed,
    }
    out_p = ROOT / args.out
    out_p.write_text(json.dumps(report, indent=2))
    print(f"\nDONE in {elapsed}s (peak {report['peak_gb']} GB, swap {report['swap']}) -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
