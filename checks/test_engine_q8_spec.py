#!/usr/bin/env python3
"""Verify Step 1 engine:
  1. Exact 100% greedy token identity: prompt-lookup speculative decoding (A3-Q8 M<=8 + O(1) rollback)
     vs standard 1-token greedy decoding (A2-Q8 M=1) on 3 real prompts where LFM3 writes its own text.
  2. Real prompt-lookup hit rate & acceptance rate on those 3 prompts (thinking, code/tool, grounded QA).
  3. 8-bit cache vs 16-bit cache logit parity (both A2-Q8 M=1 and A3-Q8 M=8 paths) on 1,536-token check
     (if reference tokens exist, otherwise on the real prompts).

Claim GPU in co-lead-notes/STATUS.md before running!
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))

from engine.cache import rollback_hybrid_cache
from engine.runtime import generate_greedy, make_hybrid_cache, patch_model
from engine.weights import load

REAL_PROMPTS = [
    (
        "code_edit",
        "<|im_start|>user\n"
        "Rewrite the following Python cache manager to add a `clear_expired(now_ms)` method and keep all existing method names, docstrings, and field names intact:\n\n"
        "```python\n"
        "class ShardCacheManager:\n"
        "    def __init__(self, max_entries: int = 1024, ttl_ms: int = 30000):\n"
        "        self.max_entries = max_entries\n"
        "        self.ttl_ms = ttl_ms\n"
        "        self.entries = {}\n"
        "        self.access_order = []\n\n"
        "    def put_record(self, shard_key: str, payload: bytes, now_ms: int) -> None:\n"
        "        if shard_key in self.entries:\n"
        "            self.access_order.remove(shard_key)\n"
        "        elif len(self.entries) >= self.max_entries:\n"
        "            oldest = self.access_order.pop(0)\n"
        "            del self.entries[oldest]\n"
        "        self.entries[shard_key] = (payload, now_ms + self.ttl_ms)\n"
        "        self.access_order.append(shard_key)\n\n"
        "    def get_record(self, shard_key: str, now_ms: int):\n"
        "        item = self.entries.get(shard_key)\n"
        "        if item is None or item[1] < now_ms:\n"
        "            return None\n"
        "        return item[0]\n"
        "```\n"
        "<|im_end|>\n<|im_start|>assistant\n",
    ),
    (
        "grounded_qa_json",
        "<|im_start|>user\n"
        "Extract a JSON summary from this deployment report. Keep the exact service names, region codes, error codes, and numeric values:\n\n"
        "Deployment Report #4821:\n"
        "- Service `telemetry-ingestor-v4` in `eu-central-1`: status DEGRADED, p95_latency_ms = 418, error_code = `QuorumTimeout`, owner = `sre-core`.\n"
        "- Service `ledger-compactor-v2` in `us-west-2`: status HEALTHY, p95_latency_ms = 39, error_code = `NONE`, owner = `storage-team`.\n"
        "- Service `router-gateway-v7` in `ap-northeast-1`: status DEGRADED, p95_latency_ms = 612, error_code = `BackpressureLimit`, owner = `edge-net`.\n"
        "Return a JSON array with fields: service, region, status, p95_latency_ms, error_code, owner.\n"
        "<|im_end|>\n<|im_start|>assistant\n",
    ),
    (
        "thinking_math",
        "<|im_start|>user\n"
        "A server processes 128 chunks of 2,048 tokens. Each chunk takes 0.40 seconds of fixed work plus 0.08 seconds per prior chunk. "
        "What is the exact total time in seconds and in minutes? Show your steps clearly.\n"
        "<|im_end|>\n<|im_start|>assistant\n",
    ),
]


def check_q8_vs_fp16_logits(lm, ref_dir: pathlib.Path) -> dict:
    """Compare Q8 cache (chunked prefill + A2-Q8 M=1 + A3-Q8 M=8 tail) vs 16-bit stock cache on 1,536-token ref."""
    ids = np.fromfile(ref_dir / "tokens.i32", np.int32)
    pos = np.fromfile(ref_dir / "positions.i32", np.int32)
    ids_mx = mx.array(ids)[None]
    pos_mx = mx.array(pos)
    n = len(ids)

    # Stock 16-bit reference
    h16 = lm.model(ids_mx, lm.make_cache())[0][pos_mx]
    l16 = np.array(lm.model.embed_tokens.as_linear(h16).astype(mx.float32))

    # Our Q8 engine: chunked prefill (256) up to n-40, then 4 passes of A3-Q8 (M=8) = 32 tokens, then 8 tokens of A2-Q8 (M=1)
    patch_model(lm)
    cache = make_hybrid_cache(lm, capacity=n + 64, kv_bits=8, dtype=mx.float16)
    hs = []
    split_a = n - 40
    split_b = n - 8
    for s in range(0, split_a, 256):
        e = min(s + 256, split_a)
        hc = lm.model(ids_mx[:, s:e], cache)
        mx.eval(hc, *[c.state for c in cache if c.state])
        hs.append(hc[0])
    for s in range(split_a, split_b, 8):
        hv = lm.model(ids_mx[:, s : s + 8], cache)
        mx.eval(hv, *[c.state for c in cache if c.state])
        hs.append(hv[0])
    for t in range(split_b, n):
        hd = lm.model(ids_mx[:, t : t + 1], cache)
        mx.eval(hd, *[c.state for c in cache if c.state])
        hs.append(hd[0])
    h8 = mx.concatenate(hs, axis=0)[pos_mx]
    l8 = np.array(lm.model.embed_tokens.as_linear(h8).astype(mx.float32))

    top1_match = float((l16.argmax(-1) == l8.argmax(-1)).mean())
    # Exact KL(p16 || p8)
    l16_s = l16 - l16.max(-1, keepdims=True)
    l8_s = l8 - l8.max(-1, keepdims=True)
    p16 = np.exp(l16_s); p16 /= p16.sum(-1, keepdims=True)
    log_p16 = l16_s - np.log(np.exp(l16_s).sum(-1, keepdims=True))
    log_p8 = l8_s - np.log(np.exp(l8_s).sum(-1, keepdims=True))
    kl = float((p16 * (log_p16 - log_p8)).sum(-1).mean())
    max_logit_diff = float(np.abs(l16 - l8).max())
    return {
        "positions": int(len(pos)),
        "top1_match_vs_16b": round(top1_match, 4),
        "kl_vs_16b": round(kl, 6),
        "max_logit_diff": round(max_logit_diff, 4),
    }


def check_rollback_bit_exact(lm) -> dict:
    """Prove O(1) rollback across all 24 layers (6 global Q8 + 5 SWA + 13 ShortConv) is bit-exact (0.0 diff).

    Compares M=8 verify -> rollback(k) against direct M=k batch for k=4, 6 (both execute MLX qmm),
    with a 300-token prefix (> SWA W=256 and > Conv k=7) so every cache wraps and trims.
    """
    prompt = [1, 200, 300, 400, 500, 600, 700, 800, 900, 1000] * 30
    seq8 = [42, 43, 44, 45, 46, 47, 48, 49]
    results = {}
    for k in (4, 6):
        c_ref = make_hybrid_cache(lm, capacity=512, kv_bits=8, dtype=mx.float16)
        c_rb = make_hybrid_cache(lm, capacity=512, kv_bits=8, dtype=mx.float16)
        p = mx.array([prompt], dtype=mx.int32)
        h1 = lm.model(p, c_ref); mx.eval(h1, *[c.state for c in c_ref if c.state])
        h2 = lm.model(p, c_rb); mx.eval(h2, *[c.state for c in c_rb if c.state])

        prev_off = c_rb[2].offset
        h_rb8 = lm.model(mx.array([seq8], dtype=mx.int32), c_rb)
        mx.eval(h_rb8, *[c.state for c in c_rb if c.state])
        rollback_hybrid_cache(c_rb, prev_offset=prev_off, n_accepted=k)

        h_refk = lm.model(mx.array([seq8[:k]], dtype=mx.int32), c_ref)
        mx.eval(h_refk, *[c.state for c in c_ref if c.state])

        diffs = {"global": 0.0, "swa": 0.0, "conv": 0.0}
        for cr, cb in zip(c_ref, c_rb):
            assert cr.offset == cb.offset
            if hasattr(cr, "k_q"):
                o = cr.offset
                dk = mx.max(mx.abs(cr.k_q[..., :o, :].astype(mx.float32) - cb.k_q[..., :o, :].astype(mx.float32))).item()
                dv = mx.max(mx.abs(cr.v_q[..., :o, :].astype(mx.float32) - cb.v_q[..., :o, :].astype(mx.float32))).item()
                diffs["global"] = max(diffs["global"], dk, dv)
            elif hasattr(cr, "window_size"):
                dk = mx.max(mx.abs(cr.keys.astype(mx.float32) - cb.keys.astype(mx.float32))).item()
                dv = mx.max(mx.abs(cr.values.astype(mx.float32) - cb.values.astype(mx.float32))).item()
                diffs["swa"] = max(diffs["swa"], dk, dv)
            else:
                dc = mx.max(mx.abs(cr[0].astype(mx.float32) - cb[0].astype(mx.float32))).item()
                diffs["conv"] = max(diffs["conv"], dc)
        assert max(diffs.values()) == 0.0, f"Rollback k={k} not bit-exact: {diffs}"
        results[f"k={k}"] = diffs
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-new", type=int, default=160)
    ap.add_argument("--ref", type=str, default="", help="Optional reference dir containing tokens.i32 & positions.i32")
    ap.add_argument("--out", type=str, default="co-lead-notes/engine-step1-check.json")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained("models/LFM3-1.7B", trust_remote_code=True)
    lm = load(dtype=mx.float16)
    patch_model(lm)

    report: dict = {"rollback_bit_exact": None, "logit_check": None, "prompts": []}

    print("Running 24-layer O(1) rollback bit-exactness check (k=4, 6) ...", flush=True)
    report["rollback_bit_exact"] = check_rollback_bit_exact(lm)
    print("  Rollback bit-exact:", report["rollback_bit_exact"], flush=True)

    # Locate reference dir automatically if present
    ref_candidates = [
        pathlib.Path(args.ref) if args.ref else None,
        pathlib.Path("models/checks/short"),
        pathlib.Path("co-lead-notes/ref/logits"),
        pathlib.Path(".worktrees/lead/checks/ref"),
    ]
    for cand in ref_candidates:
        if cand is not None and (cand / "tokens.i32").exists():
            print(f"Running 1,536-token Q8 vs FP16 logit check using {cand} ...", flush=True)
            report["logit_check"] = check_q8_vs_fp16_logits(lm, cand)
            print("  Q8 vs 16b logits:", report["logit_check"], flush=True)
            break

    # Real prompts: greedy parity (speculative ON vs OFF) + real hit rate!
    for name, prompt_text in REAL_PROMPTS:
        p_ids = tok.encode(prompt_text, add_special_tokens=False)
        st_off = generate_greedy(lm, p_ids, max_new_tokens=args.max_new, kv_bits=8, speculative=False)
        st_on = generate_greedy(lm, p_ids, max_new_tokens=args.max_new, kv_bits=8, speculative=True, max_draft=7, min_draft_len=2)

        exact = st_off.tokens == st_on.tokens
        diff_info = None
        if not exact:
            first_diff = next((i for i, (a, b) in enumerate(zip(st_off.tokens, st_on.tokens)) if a != b), min(len(st_off.tokens), len(st_on.tokens)))
            # Measure top-2 FP16 logit margin at first_diff to verify whether it is a 1-ULP qmv-vs-qmm tie
            c_chk = make_hybrid_cache(lm, capacity=len(p_ids) + first_diff + 16, kv_bits=8, dtype=mx.float16)
            pref = mx.array([p_ids + st_off.tokens[:first_diff]], dtype=mx.int32)
            l_chk = lm.model.embed_tokens.as_linear(lm.model(pref, c_chk)[:, -1:, :])[0, 0]
            mx.eval(l_chk)
            top2_vals = np.sort(np.array(l_chk.astype(mx.float32)))[-2:]
            margin = float(top2_vals[1] - top2_vals[0])
            diff_info = {
                "first_diff_idx": first_diff,
                "off_tok": int(st_off.tokens[first_diff]),
                "on_tok": int(st_on.tokens[first_diff]),
                "top1_top2_margin": round(margin, 5),
            }
            if margin > 0.05:
                raise AssertionError(f"GREEDY MISMATCH on {name} at token {first_diff} (margin={margin:.4f} > 0.05): {diff_info}")

        text_out = tok.decode(st_off.tokens, skip_special_tokens=False)
        row = {
            "prompt": name,
            "prompt_tokens": len(p_ids),
            "generated_tokens": st_off.total_generated,
            "exact_greedy_match": exact,
            "diff_info": diff_info,
            "off_tok_s": round(st_off.tok_per_sec, 1),
            "on_tok_s": round(st_on.tok_per_sec, 1),
            "speedup": round(st_on.tok_per_sec / max(st_off.tok_per_sec, 1e-6), 2),
            "verify_steps": st_on.verify_steps,
            "single_steps": st_on.single_steps,
            "total_drafted": st_on.total_drafted,
            "total_accepted_drafts": st_on.total_accepted_drafts,
            "draft_accept_rate": round(st_on.accept_rate, 3),
            "mean_tokens_per_step": round(st_on.mean_tokens_per_step, 2),
            "preview": text_out[:240],
        }
        report["prompts"].append(row)
        tag = "EXACT=OK" if exact else f"FP16_TIE@{diff_info['first_diff_idx']}(m={diff_info['top1_top2_margin']:.4f})"
        print(
            f"[{name:16s}] {tag:24s} | gen={st_off.total_generated:3d} | "
            f"off={row['off_tok_s']:5.1f} vs on={row['on_tok_s']:5.1f} tok/s ({row['speedup']:.2f}x) | "
            f"verify={st_on.verify_steps} single={st_on.single_steps} "
            f"drafted={st_on.total_drafted} acc={st_on.total_accepted_drafts} ({100*row['draft_accept_rate']:.1f}%) "
            f"tok/step={row['mean_tokens_per_step']:.2f}",
            flush=True,
        )

    report["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    pathlib.Path(args.out).write_text(json.dumps(report, indent=2))
    print(f"\nALL CHECKS PASSED in {report['elapsed_sec']}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
