#!/usr/bin/env python3
"""Step 0 BF16 long-context attention, gate, and key-bound diagnostic for LFM3-1.7B.

Measures on real retrieval prompts (chunked prefill, zero full attention map storage):
  1. Per-layer & per-head gate stats: raw gate and relative gate/max_h(gate),
     per token, per 64-token Q-tile, and per 4-head KV group.
  2. Per-layer & per-head 64-token KV block mass on sampled query rows:
     blocks needed for 90/95/99% mass (per head AND per-KV-group union),
     block-0 sink mass, breakdown by distance bucket (<256, 256..2K, 2K..8K, 8K..32K, >=32K),
     far-only sparsity, and planted-needle block mass at retrieval tokens.
  3. Key-bound tightness: unrotated 64 NoPE dims (32..63, 96..127) vs rotated 64 RoPE dims
     (0..31, 64..95) vs full 128 dims, for both Quest min/max box bounds and center+radius
     spherical bounds (exact provable skip rate + Top-5/10/20% mass & needle recall).
  4. XAttention antidiagonal proxy (stride 8 & 16, per KV group) on sampled 64-token Q-tiles.
  5. KV outlier ratios & simulated Q8 / naive Q4 / KIVI Q4 / Hadamard Q4 attention error.
  6. End-to-end greedy answer check on the 4 planted facts + vm.swapusage.

DO NOT run while another lead holds the GPU in co-lead-notes/STATUS.md.
Use `--dry-run-cpu` to verify all math on tiny synthetic CPU tensors without touching GPU.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import subprocess
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from prompts import PromptBundle, build_retrieval_prompt

# LFM3-1.7B exact partial-RoPE layout (modeling_lfm3.py:108-124, 160-165):
# First 32 high-freq pairs rotate (i, i+64) for i=0..31; remaining 32 pairs (i, i+64) for i=32..63 are unrotated.
ROPE_IDX = list(range(0, 32)) + list(range(64, 96))
NOPE_IDX = list(range(32, 64)) + list(range(96, 128))
GATE_THRESHOLDS = (0.01, 0.05, 0.10, 0.20)
MASS_TARGETS = (0.90, 0.95, 0.99)
DIST_BUCKETS = (
    ("local_<256", 0, 256),
    ("near_256_2K", 256, 2048),
    ("mid_2K_8K", 2048, 8192),
    ("far_8K_32K", 8192, 32768),
    ("vfar_>=32K", 32768, 10**9),
)
GLOBAL_LAYERS = (2, 6, 10, 14, 18, 22)


def get_swap_usage() -> str:
    try:
        out = subprocess.check_output(["sysctl", "vm.swapusage"], text=True, timeout=5)
        return out.strip()
    except Exception as exc:
        return f"unavailable ({exc})"


def make_hadamard(n: int, device: torch.device) -> torch.Tensor:
    """Normalized n x n Sylvester Walsh-Hadamard orthogonal matrix (n must be power of 2)."""
    h = torch.tensor([[1.0]], dtype=torch.float32, device=device)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / math.sqrt(n)


def quant_dequant_group(x: torch.Tensor, bits: int, group_size: int = 32, dim: int = -1) -> torch.Tensor:
    """Symmetric group-wise uniform quantization simulation along `dim`."""
    x = x.float()
    if dim != -1:
        x = x.transpose(dim, -1)
    orig_shape = x.shape
    length = orig_shape[-1]
    pad = (group_size - (length % group_size)) % group_size
    if pad:
        x_pad = F.pad(x, (0, pad))
    else:
        x_pad = x
    g = x_pad.reshape(*orig_shape[:-1], -1, group_size)
    qmax = float((1 << (bits - 1)) - 1)  # 7 for 4-bit, 127 for 8-bit
    scale = g.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / qmax
    q = torch.round(g / scale).clamp(-qmax - 1.0, qmax)
    dq = (q * scale).reshape(*orig_shape[:-1], -1)[..., :length]
    if dim != -1:
        dq = dq.transpose(dim, -1)
    return dq


def select_sample_positions(total_len: int, query_start_tok: int, n_body_samples: int = 96, n_tail_samples: int = 32) -> tuple[list[int], set[int]]:
    """Select stratified query positions across the prompt plus the retrieval query tail."""
    # Start sampling from >= 512 so there are meaningful causal blocks; concentrate on deeper positions too
    body_end = max(512, query_start_tok)
    if body_end <= 512:
        body_pos = list(range(64, total_len, max(1, total_len // max(1, n_body_samples))))
    else:
        # Stratified: 1/4 in [10%, 35%], 1/4 in [35%, 65%], 1/2 in [65%, query_start]
        lo = max(256, int(0.10 * body_end))
        body_pos = [
            int(lo + i * (body_end - 1 - lo) / max(1, n_body_samples - 1))
            for i in range(n_body_samples)
        ]
    # Retrieval query tail: last n_tail_samples tokens (covering the retrieval questions + answer prefix)
    tail_lo = max(query_start_tok, total_len - n_tail_samples)
    tail_pos = list(range(tail_lo, total_len))
    all_pos = sorted(set(body_pos) | set(tail_pos))
    return all_pos, set(tail_pos)


def select_xattn_tile_starts(total_len: int, query_start_tok: int, block_size: int = 64) -> list[int]:
    """Choose 4 complete 64-token Q-tiles at ~35%, 60%, 85%, and last full tile before/at query."""
    max_start = ((total_len // block_size) - 1) * block_size
    if max_start < block_size:
        return []
    fracs = [0.35, 0.60, 0.85, 0.99]
    starts = []
    for f in fracs:
        st = (int(f * max_start) // block_size) * block_size
        st = max(block_size, min(st, max_start))
        if st not in starts:
            starts.append(st)
    return sorted(starts)


class GlobalLayerTracker:
    """Online accumulator for one global attention layer (no full attention map stored)."""

    def __init__(
        self,
        layer_idx: int,
        total_len: int,
        sample_positions: list[int],
        tail_set: set[int],
        xattn_tile_starts: list[int],
        needle_blocks: list[int],
        block_size: int = 64,
        num_q_heads: int = 16,
        num_kv_heads: int = 4,
    ):
        self.layer_idx = layer_idx
        self.total_len = total_len
        self.sample_set = set(sample_positions)
        self.tail_set = tail_set
        self.xattn_tile_starts = set(xattn_tile_starts)
        self.needle_blocks = needle_blocks
        self.block_size = block_size
        self.Hq = num_q_heads
        self.Hkv = num_kv_heads
        self.gqa = num_q_heads // num_kv_heads

        # Exact gates for ALL tokens (tiny: 65536 * 16 * 2B = 2 MB max per layer)
        self.gates_chunks: list[torch.Tensor] = []

        # Accumulators over sampled query rows
        self.n_queries_all = 0
        self.n_queries_tail = 0

        # Per-head block counts/fractions for 90/95/99% mass: [3, Hq]
        self.head_blk_frac_sum = torch.zeros(len(MASS_TARGETS), self.Hq, dtype=torch.float64)
        self.head_blk_cnt_sum = torch.zeros(len(MASS_TARGETS), self.Hq, dtype=torch.float64)
        self.head_sink0_sum = torch.zeros(self.Hq, dtype=torch.float64)

        # Per-KV-group UNION block fractions:
        # (a) naive union of per-head top-p sets, (b) optimal group-ranked set covering all 4 heads
        self.grp_union_frac_sum = torch.zeros(len(MASS_TARGETS), self.Hkv, dtype=torch.float64)
        self.grp_opt_frac_sum = torch.zeros(len(MASS_TARGETS), self.Hkv, dtype=torch.float64)
        self.grp_union_cnt_sum = torch.zeros(len(MASS_TARGETS), self.Hkv, dtype=torch.float64)

        # Distance-bucket mass share [len(DIST_BUCKETS), Hq] & counts of queries with blocks in bucket
        self.dist_mass_sum = torch.zeros(len(DIST_BUCKETS), self.Hq, dtype=torch.float64)
        self.dist_q_cnt = torch.zeros(len(DIST_BUCKETS), dtype=torch.float64)

        # Far-only sparsity (d >= 2048 and d >= 8192):
        # fraction of far blocks holding 90/95/99% of far mass (per-head and per-KV-group union)
        self.far2k_head_frac_sum = torch.zeros(len(MASS_TARGETS), self.Hq, dtype=torch.float64)
        self.far2k_grp_frac_sum = torch.zeros(len(MASS_TARGETS), self.Hkv, dtype=torch.float64)
        self.far2k_q_cnt = 0

        self.far8k_head_frac_sum = torch.zeros(len(MASS_TARGETS), self.Hq, dtype=torch.float64)
        self.far8k_grp_frac_sum = torch.zeros(len(MASS_TARGETS), self.Hkv, dtype=torch.float64)
        self.far8k_q_cnt = 0

        # Needle-block mass at retrieval tail queries: [num_needles, Hq]
        self.needle_mass_tail_sum = torch.zeros(len(needle_blocks), self.Hq, dtype=torch.float64)
        self.needle_mass_tail_max = torch.zeros(len(needle_blocks), self.Hq, dtype=torch.float64)

        # Key-bound stats (5 bound methods x {provable_skip_all, provable_skip_far2k, top5, top10, top20, grp_top10, grp_top20, needle_top10})
        self.bound_names = (
            "full_minmax",
            "nope_minmax_plus_rope_norm",
            "nope_only_minmax",
            "full_sphere",
            "nope_sphere_plus_rope_norm",
        )
        self.bound_stats: dict[str, dict[str, float]] = {
            name: {
                "skip_all_sum": 0.0,
                "skip_far2k_sum": 0.0,
                "far2k_cnt": 0.0,
                "top5_mass_sum": 0.0,
                "top10_mass_sum": 0.0,
                "top20_mass_sum": 0.0,
                "grp_top10_mass_sum": 0.0,
                "grp_top20_mass_sum": 0.0,
                "needle_top10_hits": 0.0,
                "needle_total": 0.0,
                "q_cnt": 0.0,
            }
            for name in self.bound_names
        }
        # Extra page-size comparison for Quest (P=16 and P=32) on last 16 tail queries
        self.quest_page_stats: dict[int, dict[str, float]] = {
            p: {"full_top10": 0.0, "nope_only_top10": 0.0, "nope_plus_norm_top10": 0.0, "cnt": 0.0}
            for p in (16, 32)
        }

        # XAttention antidiagonal proxy stats (stride 8 & 16, per KV-group)
        self.xattn_stats: dict[int, dict[str, float]] = {
            s: {"top10": 0.0, "top20": 0.0, "top30": 0.0, "top40": 0.0, "cnt": 0.0}
            for s in (8, 16)
        }

        # KV outlier & quantization simulation stats (recorded on tail queries)
        self.kv_quant_stats: dict[str, list[float]] = {
            "k_nope_outlier": [],
            "k_rope_outlier": [],
            "v_outlier": [],
            "q8_cos": [],
            "q8_rel_l2": [],
            "naive_q4_cos": [],
            "naive_q4_rel_l2": [],
            "kivi_q4_cos": [],
            "kivi_q4_rel_l2": [],
            "hadamard_q4_cos": [],
            "hadamard_q4_rel_l2": [],
        }

    def record_chunk(
        self,
        q: torch.Tensor,          # (1, Hq, C, D) post-RoPE
        k_full: torch.Tensor,     # (1, Hkv, T_end, D) post-RoPE accumulated KV
        v_full: torch.Tensor,     # (1, Hkv, T_end, D) accumulated V
        gate: torch.Tensor,       # (1, C, Hq) sigmoid(gate_proj(x))
        chunk_start: int,
    ) -> None:
        """Called during chunked prefill for this global layer."""
        C = q.shape[2]
        T_end = k_full.shape[2]
        D = q.shape[3]
        B = self.block_size
        scale = 1.0 / math.sqrt(D)

        # 1. Save exact gates on CPU (fp16)
        self.gates_chunks.append(gate[0].detach().to(device="cpu", dtype=torch.float16))

        # 2. Find sampled query positions inside [chunk_start, chunk_start + C)
        local_samples = [
            (pos, pos - chunk_start)
            for pos in range(chunk_start, chunk_start + C)
            if pos in self.sample_set
        ]
        if local_samples:
            self._analyze_sampled_queries(q, k_full, v_full, local_samples, scale)

        # 3. Check if any XAttention 64-token Q-tile lies completely inside this chunk
        for t_start in range(chunk_start, chunk_start + C):
            if t_start in self.xattn_tile_starts and (t_start - chunk_start + B) <= C:
                rel = t_start - chunk_start
                self._analyze_xattn_tile(
                    q[0, :, rel : rel + B, :],
                    k_full[0, :, : t_start + B, :],
                    t_start,
                    scale,
                )

    @torch.no_grad()
    def _analyze_sampled_queries(
        self,
        q: torch.Tensor,
        k_full: torch.Tensor,
        v_full: torch.Tensor,
        local_samples: list[tuple[int, int]],
        scale: float,
    ) -> None:
        device = q.device
        B = self.block_size
        T_end = k_full.shape[2]
        D = k_full.shape[3]
        n_full_blocks = T_end // B
        n_blocks_tot = (T_end + B - 1) // B

        # Precompute per-64-token-block key summaries ONCE for this chunk (tiny!)
        k_f = k_full[0].float()  # (Hkv, T_end, D)
        pad_len = n_blocks_tot * B - T_end
        k_pad = F.pad(k_f, (0, 0, 0, pad_len)) if pad_len > 0 else k_f
        k_blk = k_pad.reshape(self.Hkv, n_blocks_tot, B, D)
        # Mask out padded tail positions for min/max/radius on the last partial block
        if pad_len > 0:
            valid_last = B - pad_len
            # Replicate last valid token into padded slots so min/max/center/radius are exact!
            k_blk[:, -1, valid_last:, :] = k_blk[:, -1, valid_last - 1 : valid_last, :]

        # Block min/max, center, radius (full 128 dims, NoPE 64 dims, RoPE 64 dims)
        k_min_full = k_blk.amin(dim=2)  # (Hkv, n_blk, D)
        k_max_full = k_blk.amax(dim=2)
        k_ctr_full = k_blk.mean(dim=2)
        k_rad_full = (k_blk - k_ctr_full.unsqueeze(2)).norm(dim=-1).amax(dim=2)  # (Hkv, n_blk)

        nope_t = torch.tensor(NOPE_IDX, device=device, dtype=torch.long)
        rope_t = torch.tensor(ROPE_IDX, device=device, dtype=torch.long)

        k_blk_nope = k_blk.index_select(-1, nope_t)
        k_blk_rope = k_blk.index_select(-1, rope_t)
        k_min_nope = k_blk_nope.amin(dim=2)
        k_max_nope = k_blk_nope.amax(dim=2)
        k_ctr_nope = k_blk_nope.mean(dim=2)
        k_rad_nope = (k_blk_nope - k_ctr_nope.unsqueeze(2)).norm(dim=-1).amax(dim=2)
        k_maxnorm_rope = k_blk_rope.norm(dim=-1).amax(dim=2)  # (Hkv, n_blk)

        # Process sampled queries one-by-one (or tiny batches) -> peak ~4 MB!
        k_rep = k_f.repeat_interleave(self.gqa, dim=0)  # (Hq, T_end, D) view/copy on MPS
        # Wait: avoid materializing k_rep (16 x 64K x 128 x 4B = 512 MB)! Compute per KV group directly!
        del k_rep

        # Also check if we should run KV quant simulation once at the very end of the prompt
        run_kv_quant_pos = max(pos for pos, _ in local_samples) if any(pos in self.tail_set for pos, _ in local_samples) else -1
        if run_kv_quant_pos == self.total_len - 1:
            self._analyze_kv_quant(q, k_f, v_full[0].float(), local_samples, scale, nope_t, rope_t)

        # Also check Quest P=16 and P=32 page-size comparison on up to 8 tail queries
        tail_for_pages = [item for item in local_samples if item[0] in self.tail_set][-8:]
        if tail_for_pages:
            self._analyze_quest_pages(q, k_f, tail_for_pages, scale, nope_t, rope_t)

        for pos, rel in local_samples:
            q_row = q[0, :, rel, :].float()  # (Hq, D)
            q_g = q_row.reshape(self.Hkv, self.gqa, D)  # (Hkv, 4, D)
            n_valid_tok = pos + 1
            n_blk = (n_valid_tok + B - 1) // B

            # Exact FP32 scores: (Hkv, 4, n_valid_tok) -> (Hq, n_valid_tok)
            scores = torch.matmul(q_g, k_f[:, :n_valid_tok, :].transpose(-1, -2)) * scale
            scores = scores.reshape(self.Hq, n_valid_tok)
            max_score = scores.amax(dim=-1)  # (Hq,)
            probs = torch.softmax(scores, dim=-1)  # (Hq, n_valid_tok)

            # Reduce probs to 64-token blocks on the fly
            p_pad_len = n_blk * B - n_valid_tok
            p_pad = F.pad(probs, (0, p_pad_len)) if p_pad_len > 0 else probs
            blk_mass = p_pad.reshape(self.Hq, n_blk, B).sum(dim=-1)  # (Hq, n_blk)
            blk_mass_cpu = blk_mass.cpu()

            self.n_queries_all += 1
            self.head_sink0_sum += blk_mass_cpu[:, 0].double()

            # Per-head blocks for 90/95/99%
            sorted_m, sorted_idx = torch.sort(blk_mass_cpu, dim=-1, descending=True)
            csum = torch.cumsum(sorted_m, dim=-1)
            for ti, tgt in enumerate(MASS_TARGETS):
                # first index where csum >= tgt (+1 for count)
                reached = (csum >= tgt).to(torch.int64)
                first_idx = reached.argmax(dim=-1)
                # if never reached due to fp rounding, use n_blk - 1
                has_any = reached.any(dim=-1)
                cnt = torch.where(has_any, first_idx + 1, torch.full_like(first_idx, n_blk))
                self.head_blk_cnt_sum[ti] += cnt.double()
                self.head_blk_frac_sum[ti] += cnt.double() / float(n_blk)

                # Per-KV-group UNION of the 4 heads' top-p sets
                for g in range(self.Hkv):
                    union_mask = torch.zeros(n_blk, dtype=torch.bool)
                    for h_off in range(self.gqa):
                        h = g * self.gqa + h_off
                        c_h = int(cnt[h].item())
                        union_mask[sorted_idx[h, :c_h]] = True
                    u_cnt = int(union_mask.sum().item())
                    self.grp_union_cnt_sum[ti, g] += u_cnt
                    self.grp_union_frac_sum[ti, g] += u_cnt / float(n_blk)

                    # Optimal KV-group ranking: sort blocks by max_{h in g} blk_mass[h, b]
                    grp_m = blk_mass_cpu[g * self.gqa : (g + 1) * self.gqa]  # (4, n_blk)
                    order = torch.argsort(grp_m.amax(dim=0), descending=True)
                    grp_csum = torch.cumsum(grp_m[:, order], dim=-1)  # (4, n_blk)
                    all_ok = (grp_csum >= tgt).all(dim=0).to(torch.int64)
                    opt_cnt = int(all_ok.argmax().item()) + 1 if all_ok.any() else n_blk
                    self.grp_opt_frac_sum[ti, g] += opt_cnt / float(n_blk)

            # Distance buckets: distance d = pos - min(pos, (b+1)*B - 1)
            blk_ids = torch.arange(n_blk)
            blk_end = torch.clamp((blk_ids + 1) * B - 1, max=pos)
            blk_dist = pos - blk_end  # 0 for current block, ~64 for previous, etc.
            for bi, (_, d_lo, d_hi) in enumerate(DIST_BUCKETS):
                m_dist = (blk_dist >= d_lo) & (blk_dist < d_hi)
                if m_dist.any():
                    self.dist_mass_sum[bi] += blk_mass_cpu[:, m_dist].sum(dim=-1).double()
                    self.dist_q_cnt[bi] += 1.0

            # Far-only sparsity (d >= 2048 and d >= 8192)
            for far_thresh, h_sum, g_sum, cnt_attr in (
                (2048, self.far2k_head_frac_sum, self.far2k_grp_frac_sum, "far2k_q_cnt"),
                (8192, self.far8k_head_frac_sum, self.far8k_grp_frac_sum, "far8k_q_cnt"),
            ):
                fmask = blk_dist >= far_thresh
                n_far = int(fmask.sum().item())
                if n_far >= 4:
                    setattr(self, cnt_attr, getattr(self, cnt_attr) + 1)
                    fm = blk_mass_cpu[:, fmask]  # (Hq, n_far)
                    ftot = fm.sum(dim=-1, keepdim=True).clamp(min=1e-12)
                    fnorm = fm / ftot
                    fsort, fidx = torch.sort(fnorm, dim=-1, descending=True)
                    fcsum = torch.cumsum(fsort, dim=-1)
                    for ti, tgt in enumerate(MASS_TARGETS):
                        r = (fcsum >= tgt).to(torch.int64)
                        c = torch.where(r.any(dim=-1), r.argmax(dim=-1) + 1, torch.full((self.Hq,), n_far))
                        h_sum[ti] += c.double() / float(n_far)
                        for g in range(self.Hkv):
                            um = torch.zeros(n_far, dtype=torch.bool)
                            for ho in range(self.gqa):
                                h = g * self.gqa + ho
                                um[fidx[h, : int(c[h].item())]] = True
                            g_sum[ti, g] += float(um.sum().item()) / float(n_far)

            # Needle-block mass on retrieval tail
            is_tail = pos in self.tail_set
            if is_tail:
                self.n_queries_tail += 1
                for ni, nb in enumerate(self.needle_blocks):
                    if 0 <= nb < n_blk:
                        nm = blk_mass_cpu[:, nb].double()
                        self.needle_mass_tail_sum[ni] += nm
                        self.needle_mass_tail_max[ni] = torch.maximum(self.needle_mass_tail_max[ni], nm)

            # Key-bound evaluation (exact math upper bounds + Quest Top-M recall)
            if n_blk >= 10:
                self._eval_bounds(
                    q_g=q_g,
                    k_min_full=k_min_full[:, :n_blk, :],
                    k_max_full=k_max_full[:, :n_blk, :],
                    k_ctr_full=k_ctr_full[:, :n_blk, :],
                    k_rad_full=k_rad_full[:, :n_blk],
                    k_min_nope=k_min_nope[:, :n_blk, :],
                    k_max_nope=k_max_nope[:, :n_blk, :],
                    k_ctr_nope=k_ctr_nope[:, :n_blk, :],
                    k_rad_nope=k_rad_nope[:, :n_blk],
                    k_maxnorm_rope=k_maxnorm_rope[:, :n_blk],
                    nope_t=nope_t,
                    rope_t=rope_t,
                    max_score=max_score,
                    blk_mass=blk_mass,
                    blk_dist_cpu=blk_dist,
                    scale=scale,
                    is_tail=is_tail,
                )

    @torch.no_grad()
    def _eval_bounds(
        self,
        q_g: torch.Tensor,                # (Hkv, 4, D)
        k_min_full: torch.Tensor,         # (Hkv, n_blk, D)
        k_max_full: torch.Tensor,
        k_ctr_full: torch.Tensor,
        k_rad_full: torch.Tensor,         # (Hkv, n_blk)
        k_min_nope: torch.Tensor,         # (Hkv, n_blk, 64)
        k_max_nope: torch.Tensor,
        k_ctr_nope: torch.Tensor,
        k_rad_nope: torch.Tensor,
        k_maxnorm_rope: torch.Tensor,     # (Hkv, n_blk)
        nope_t: torch.Tensor,
        rope_t: torch.Tensor,
        max_score: torch.Tensor,          # (Hq,)
        blk_mass: torch.Tensor,           # (Hq, n_blk)
        blk_dist_cpu: torch.Tensor,       # (n_blk,)
        scale: float,
        is_tail: bool,
    ) -> None:
        n_blk = k_min_full.shape[1]
        q_nope = q_g.index_select(-1, nope_t)  # (Hkv, 4, 64)
        q_rope = q_g.index_select(-1, rope_t)  # (Hkv, 4, 64)
        q_norm_full = q_g.norm(dim=-1, keepdim=True)     # (Hkv, 4, 1)
        q_norm_nope = q_nope.norm(dim=-1, keepdim=True)  # (Hkv, 4, 1)
        q_norm_rope = q_rope.norm(dim=-1, keepdim=True)  # (Hkv, 4, 1)

        # Quest min/max box: max(q*k_min, q*k_max) = pos(q)*k_max + neg(q)*k_min -> fast matmul!
        qp_full = torch.clamp(q_g, min=0.0)
        qn_full = torch.clamp(q_g, max=0.0)
        b_full_mm = (
            torch.matmul(qp_full, k_max_full.transpose(-1, -2))
            + torch.matmul(qn_full, k_min_full.transpose(-1, -2))
        ) * scale

        qp_nope = torch.clamp(q_nope, min=0.0)
        qn_nope = torch.clamp(q_nope, max=0.0)
        b_nope_mm_only = (
            torch.matmul(qp_nope, k_max_nope.transpose(-1, -2))
            + torch.matmul(qn_nope, k_min_nope.transpose(-1, -2))
        ) * scale
        rope_norm_term = (q_norm_rope * k_maxnorm_rope.unsqueeze(1)) * scale
        b_nope_mm_plus = b_nope_mm_only + rope_norm_term

        b_full_sph = (
            torch.matmul(q_g, k_ctr_full.transpose(-1, -2))
            + q_norm_full * k_rad_full.unsqueeze(1)
        ) * scale
        b_nope_sph_plus = (
            torch.matmul(q_nope, k_ctr_nope.transpose(-1, -2))
            + q_norm_nope * k_rad_nope.unsqueeze(1)
        ) * scale + rope_norm_term

        bounds = {
            "full_minmax": b_full_mm.reshape(self.Hq, n_blk),
            "nope_minmax_plus_rope_norm": b_nope_mm_plus.reshape(self.Hq, n_blk),
            "nope_only_minmax": b_nope_mm_only.reshape(self.Hq, n_blk),
            "full_sphere": b_full_sph.reshape(self.Hq, n_blk),
            "nope_sphere_plus_rope_norm": b_nope_sph_plus.reshape(self.Hq, n_blk),
        }

        far2k_mask = (blk_dist_cpu >= 2048).to(q_g.device)
        has_far2k = bool(far2k_mask.sum().item() >= 4)
        k5 = max(1, int(round(0.05 * n_blk)))
        k10 = max(1, int(round(0.10 * n_blk)))
        k20 = max(1, int(round(0.20 * n_blk)))
        # Cutoff for exact provable skip: exp(-10) = 4.5e-5
        thresh = (max_score - 10.0).unsqueeze(-1)  # (Hq, 1)

        for name, bmat in bounds.items():
            st = self.bound_stats[name]
            st["q_cnt"] += 1.0
            # Exact provable skip rate (only valid for true upper bounds; still logged for nope_only as reference)
            skippable = (bmat < thresh).float()
            st["skip_all_sum"] += float(skippable.mean().item())
            if has_far2k:
                st["skip_far2k_sum"] += float(skippable[:, far2k_mask].mean().item())
                st["far2k_cnt"] += 1.0

            # Top-5/10/20% mass capture per head
            top20_idx = torch.topk(bmat, k=k20, dim=-1).indices  # (Hq, k20)
            gathered20 = torch.gather(blk_mass, 1, top20_idx)
            st["top5_mass_sum"] += float(gathered20[:, :k5].sum(dim=-1).mean().item())
            st["top10_mass_sum"] += float(gathered20[:, :k10].sum(dim=-1).mean().item())
            st["top20_mass_sum"] += float(gathered20.sum(dim=-1).mean().item())

            # Per-KV-group Top-10/20% (rank blocks by max_{h in group} bound)
            b_grp = bmat.reshape(self.Hkv, self.gqa, n_blk).amax(dim=1)  # (Hkv, n_blk)
            g_top20 = torch.topk(b_grp, k=k20, dim=-1).indices  # (Hkv, k20)
            g_top20_exp = g_top20.repeat_interleave(self.gqa, dim=0)  # (Hq, k20)
            g_gath = torch.gather(blk_mass, 1, g_top20_exp)
            st["grp_top10_mass_sum"] += float(g_gath[:, :k10].sum(dim=-1).mean().item())
            st["grp_top20_mass_sum"] += float(g_gath.sum(dim=-1).mean().item())

            # Needle recall in Top-10% (at tail queries, hit if ANY head or group selects needle block)
            if is_tail:
                top10_cpu = top20_idx[:, :k10].cpu()
                for nb in self.needle_blocks:
                    if 0 <= nb < n_blk:
                        # fraction of heads that include needle block in their Top-10%
                        hit_any = bool((top10_cpu == nb).any().item())
                        st["needle_top10_hits"] += 1.0 if hit_any else 0.0
                        st["needle_total"] += 1.0

    @torch.no_grad()
    def _analyze_quest_pages(
        self,
        q: torch.Tensor,
        k_f: torch.Tensor,
        tail_samples: list[tuple[int, int]],
        scale: float,
        nope_t: torch.Tensor,
        rope_t: torch.Tensor,
    ) -> None:
        T_end, D = k_f.shape[1], k_f.shape[2]
        for P in (16, 32):
            n_pg_tot = (T_end + P - 1) // P
            pad = n_pg_tot * P - T_end
            kp = F.pad(k_f, (0, 0, 0, pad)) if pad > 0 else k_f
            kb = kp.reshape(self.Hkv, n_pg_tot, P, D)
            if pad > 0:
                v_last = P - pad
                kb[:, -1, v_last:, :] = kb[:, -1, v_last - 1 : v_last, :]
            kmin_f = kb.amin(dim=2)
            kmax_f = kb.amax(dim=2)
            kb_n = kb.index_select(-1, nope_t)
            kmin_n = kb_n.amin(dim=2)
            kmax_n = kb_n.amax(dim=2)
            knorm_r = kb.index_select(-1, rope_t).norm(dim=-1).amax(dim=2)

            st = self.quest_page_stats[P]
            for pos, rel in tail_samples:
                n_tok = pos + 1
                n_pg = (n_tok + P - 1) // P
                if n_pg < 10:
                    continue
                k10 = max(1, int(round(0.10 * n_pg)))
                qg = q[0, :, rel, :].float().reshape(self.Hkv, self.gqa, D)
                sc = (torch.matmul(qg, k_f[:, :n_tok, :].transpose(-1, -2)) * scale).reshape(self.Hq, n_tok)
                pr = torch.softmax(sc, dim=-1)
                ppad = n_pg * P - n_tok
                pm = (F.pad(pr, (0, ppad)) if ppad else pr).reshape(self.Hq, n_pg, P).sum(dim=-1)

                qpf, qnf = torch.clamp(qg, min=0.0), torch.clamp(qg, max=0.0)
                bf = ((torch.matmul(qpf, kmax_f[:, :n_pg].transpose(-1, -2)) + torch.matmul(qnf, kmin_f[:, :n_pg].transpose(-1, -2))) * scale).reshape(self.Hq, n_pg)
                qn = qg.index_select(-1, nope_t)
                qr = qg.index_select(-1, rope_t)
                qpn, qnn = torch.clamp(qn, min=0.0), torch.clamp(qn, max=0.0)
                bn = ((torch.matmul(qpn, kmax_n[:, :n_pg].transpose(-1, -2)) + torch.matmul(qnn, kmin_n[:, :n_pg].transpose(-1, -2))) * scale).reshape(self.Hq, n_pg)
                bn_plus = bn + (qr.norm(dim=-1, keepdim=True) * knorm_r[:, :n_pg].unsqueeze(1) * scale).reshape(self.Hq, n_pg)

                st["full_top10"] += float(torch.gather(pm, 1, torch.topk(bf, k10, dim=-1).indices).sum(-1).mean().item())
                st["nope_only_top10"] += float(torch.gather(pm, 1, torch.topk(bn, k10, dim=-1).indices).sum(-1).mean().item())
                st["nope_plus_norm_top10"] += float(torch.gather(pm, 1, torch.topk(bn_plus, k10, dim=-1).indices).sum(-1).mean().item())
                st["cnt"] += 1.0

    @torch.no_grad()
    def _analyze_xattn_tile(
        self,
        q_tile: torch.Tensor,   # (Hq, 64, D)
        k_past: torch.Tensor,   # (Hkv, t_start + 64, D)
        t_start: int,
        scale: float,
    ) -> None:
        """Exact 64x64 block mass vs XAttention strided antidiagonal proxy (per KV group)."""
        B = self.block_size
        T_k = k_past.shape[1]
        n_blk = T_k // B
        if n_blk < 5:
            return
        D = q_tile.shape[-1]
        qg = q_tile.float().reshape(self.Hkv, self.gqa, B, D)
        kf = k_past[:, : n_blk * B, :].float()  # (Hkv, n_blk*B, D)

        # Compute exact scores for this 64-token tile: (Hkv, 4, 64, n_blk*64) -> ~4 * 4 * 64 * 32K * 4B = 134 MB max
        # To stay tiny even at 64K, loop over Hkv (4 groups -> 33 MB peak!)
        causal_tri = torch.tril(torch.ones(B, B, device=q_tile.device, dtype=torch.bool))

        for g in range(self.Hkv):
            sc = torch.matmul(qg[g], kf[g].transpose(-1, -2)) * scale  # (4, 64, n_blk*64)
            # Apply causal mask on the diagonal (last) block
            sc[:, :, (n_blk - 1) * B :] = sc[:, :, (n_blk - 1) * B :].masked_fill(~causal_tri.unsqueeze(0), float("-inf"))
            pr = torch.softmax(sc, dim=-1)  # (4, 64, n_blk*64)
            # True block mass averaged over the 64 Q rows: (4, n_blk)
            true_bm = pr.reshape(self.gqa, B, n_blk, B).sum(dim=-1).mean(dim=1)  # (4, n_blk)

            # Antidiagonal proxy: within each 64x64 block (i, j), antidiagonal has (i + j) % S == offset
            sc_blk = sc.reshape(self.gqa, B, n_blk, B)
            row_idx = torch.arange(B, device=q_tile.device)[:, None]
            col_idx = torch.arange(B, device=q_tile.device)[None, :]
            anti_sum = row_idx + col_idx  # (64, 64)

            for S in (8, 16):
                # Sample antidiagonals (i + j) % S == 0 -> exact XAttention stride-S proxy
                amask = (anti_sum % S) == 0  # (64, 64)
                # XAttention applies softmax along the strided keys for each query row, then sums per block
                # (Here we score each block by max-over-group sum of softmax over the S-strided columns!)
                # Exact strided softmax per row over all causal blocks:
                sc_sub = sc_blk.masked_fill(~amask[None, :, None, :], float("-inf"))  # (4, 64, n_blk, 64)
                pr_sub = torch.softmax(sc_sub.reshape(self.gqa, B, n_blk * B), dim=-1)
                proxy_bm = pr_sub.reshape(self.gqa, B, n_blk, B).sum(dim=-1).mean(dim=1)  # (4, n_blk)
                # Always keep local diagonal block (last block), rank remaining per KV group
                grp_proxy = proxy_bm.amax(dim=0)  # (n_blk,)
                grp_proxy[-1] = float("inf")

                st = self.xattn_stats[S]
                for pct, key in ((0.10, "top10"), (0.20, "top20"), (0.30, "top30"), (0.40, "top40")):
                    k_keep = max(1, int(round(pct * n_blk)))
                    idx = torch.topk(grp_proxy, k=k_keep).indices
                    st[key] += float(true_bm[:, idx].sum(dim=-1).mean().item())
                st["cnt"] += 1.0

    @torch.no_grad()
    def _analyze_kv_quant(
        self,
        q: torch.Tensor,
        k_f: torch.Tensor,
        v_f: torch.Tensor,
        local_samples: list[tuple[int, int]],
        scale: float,
        nope_t: torch.Tensor,
        rope_t: torch.Tensor,
    ) -> None:
        """Record K/V outlier ratios and simulated Q8 / naive-Q4 / KIVI-Q4 / Hadamard-Q4 output error."""
        device = k_f.device
        D = k_f.shape[-1]
        # Outlier ratio = max(|x|) / rms(x)
        kn = k_f.index_select(-1, nope_t)
        kr = k_f.index_select(-1, rope_t)
        self.kv_quant_stats["k_nope_outlier"].append(float((kn.abs().amax() / kn.pow(2).mean().sqrt().clamp(min=1e-8)).item()))
        self.kv_quant_stats["k_rope_outlier"].append(float((kr.abs().amax() / kr.pow(2).mean().sqrt().clamp(min=1e-8)).item()))
        self.kv_quant_stats["v_outlier"].append(float((v_f.abs().amax() / v_f.pow(2).mean().sqrt().clamp(min=1e-8)).item()))

        # Test on the final 8 tail tokens against the full accumulated KV
        tail_rels = [rel for pos, rel in local_samples if pos in self.tail_set][-8:]
        if not tail_rels:
            return
        q_sub = q[0, :, tail_rels, :].float().reshape(self.Hkv, self.gqa, len(tail_rels), D)  # (Hkv, 4, S, D)
        T_k = k_f.shape[1]

        # Exact reference attention output
        def attn_out(q_in: torch.Tensor, k_in: torch.Tensor, v_in: torch.Tensor) -> torch.Tensor:
            sc = torch.matmul(q_in, k_in.unsqueeze(1).transpose(-1, -2)) * scale
            pr = torch.softmax(sc, dim=-1)
            return torch.matmul(pr, v_in.unsqueeze(1))  # (Hkv, 4, S, D)

        ref = attn_out(q_sub, k_f, v_f)

        def record_err(prefix: str, approx: torch.Tensor) -> None:
            r_flat = ref.reshape(-1, D)
            a_flat = approx.reshape(-1, D)
            cos = F.cosine_similarity(r_flat, a_flat, dim=-1).mean().item()
            rel_l2 = ((r_flat - a_flat).norm(dim=-1) / r_flat.norm(dim=-1).clamp(min=1e-8)).mean().item()
            self.kv_quant_stats[f"{prefix}_cos"].append(float(cos))
            self.kv_quant_stats[f"{prefix}_rel_l2"].append(float(rel_l2))

        # 1. Q8_0 (group 32 along head_dim)
        record_err("q8", attn_out(q_sub, quant_dequant_group(k_f, 8, 32, dim=-1), quant_dequant_group(v_f, 8, 32, dim=-1)))
        # 2. Naive Q4 (group 32 along head_dim)
        record_err("naive_q4", attn_out(q_sub, quant_dequant_group(k_f, 4, 32, dim=-1), quant_dequant_group(v_f, 4, 32, dim=-1)))
        # 3. KIVI Q4 (per-channel K over 64-token groups, per-token V, keep last 128 tokens FP16)
        k_kivi = quant_dequant_group(k_f, 4, 64, dim=1)
        v_kivi = quant_dequant_group(v_f, 4, 32, dim=-1)
        if T_k > 128:
            k_kivi[:, -128:, :] = k_f[:, -128:, :]
            v_kivi[:, -128:, :] = v_f[:, -128:, :]
        record_err("kivi_q4", attn_out(q_sub, k_kivi, v_kivi))
        # 4. Hadamard-rotated Q4 (orthogonal WHT with deterministic Rademacher signs on Q & K, V)
        gen = torch.Generator(device="cpu").manual_seed(777 + self.layer_idx)
        signs = (torch.randint(0, 2, (D,), generator=gen, dtype=torch.float32) * 2.0 - 1.0).to(device)
        H = make_hadamard(D, device)
        q_rot = torch.matmul(q_sub * signs, H)
        k_rot = quant_dequant_group(torch.matmul(k_f * signs, H), 4, 32, dim=-1)
        v_rot = torch.matmul(quant_dequant_group(torch.matmul(v_f * signs, H), 4, 32, dim=-1), H.T) * signs
        record_err("hadamard_q4", attn_out(q_rot, k_rot, v_rot))

    def summarize(self) -> dict[str, Any]:
        gates = torch.cat(self.gates_chunks, dim=0).float()  # (N, Hq)
        N = gates.shape[0]
        B = self.block_size
        n_tiles = N // B

        max_g = gates.amax(dim=-1, keepdim=True).clamp(min=1e-12)  # (N, 1)
        rel_g = gates / max_g                                      # (N, Hq)
        rms_g = gates.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-12)
        en_g = gates / rms_g

        # Per-64-token-tile max
        g_tiles = gates[: n_tiles * B].reshape(n_tiles, B, self.Hq).amax(dim=1)       # (n_tiles, Hq)
        rg_tiles = rel_g[: n_tiles * B].reshape(n_tiles, B, self.Hq).amax(dim=1)      # (n_tiles, Hq)

        # Per-KV-group max (all 4 Q-heads in group below threshold <=> max_{h in g} < threshold)
        g_grp = gates.reshape(N, self.Hkv, self.gqa).amax(dim=-1)                     # (N, Hkv)
        rg_grp = rel_g.reshape(N, self.Hkv, self.gqa).amax(dim=-1)                    # (N, Hkv)
        g_grp_tile = g_tiles.reshape(n_tiles, self.Hkv, self.gqa).amax(dim=-1)        # (n_tiles, Hkv)
        rg_grp_tile = rg_tiles.reshape(n_tiles, self.Hkv, self.gqa).amax(dim=-1)      # (n_tiles, Hkv)

        def frac_below(t: torch.Tensor) -> dict[str, list[float]]:
            return {f"<{th:.2f}": [round(float(x), 4) for x in (t < th).float().mean(dim=0)] for th in GATE_THRESHOLDS}

        def mean_frac_below(t: torch.Tensor) -> dict[str, float]:
            return {f"<{th:.2f}": round(float((t < th).float().mean().item()), 4) for th in GATE_THRESHOLDS}

        gate_summary = {
            "raw_mean_per_head": [round(float(x), 4) for x in gates.mean(dim=0)],
            "raw_p10_p50_p90": [round(float(x), 4) for x in torch.quantile(gates.flatten(), torch.tensor([0.1, 0.5, 0.9]))],
            "rel_p10_p50_p90": [round(float(x), 4) for x in torch.quantile(rel_g.flatten(), torch.tensor([0.1, 0.5, 0.9]))],
            "token_raw_below_avg": mean_frac_below(gates),
            "token_rel_below_avg": mean_frac_below(rel_g),
            "token_energy_below_avg": mean_frac_below(en_g),
            "tile64_raw_below_avg": mean_frac_below(g_tiles),
            "tile64_rel_below_avg": mean_frac_below(rg_tiles),
            "kvgroup_tok_raw_below_avg": mean_frac_below(g_grp),
            "kvgroup_tok_rel_below_avg": mean_frac_below(rg_grp),
            "kvgroup_tile64_rel_below_avg": mean_frac_below(rg_grp_tile),
            "token_rel_below_per_head": frac_below(rel_g),
            "kvgroup_tok_rel_below_per_group": frac_below(rg_grp),
        }

        nq = max(1, self.n_queries_all)
        nt = max(1, self.n_queries_tail)

        block_summary = {
            "n_sampled_queries": self.n_queries_all,
            "n_tail_queries": self.n_queries_tail,
            "block0_sink_mass_per_head": [round(float(x), 4) for x in (self.head_sink0_sum / nq)],
            "block0_sink_mass_avg": round(float((self.head_sink0_sum / nq).mean().item()), 4),
            "per_head_frac_for_mass": {
                f"{int(tgt*100)}%": {
                    "avg": round(float((self.head_blk_frac_sum[i] / nq).mean().item()), 4),
                    "per_head": [round(float(x), 4) for x in (self.head_blk_frac_sum[i] / nq)],
                    "avg_count": round(float((self.head_blk_cnt_sum[i] / nq).mean().item()), 1),
                }
                for i, tgt in enumerate(MASS_TARGETS)
            },
            "per_kvgroup_union_frac_for_mass": {
                f"{int(tgt*100)}%": {
                    "union_avg": round(float((self.grp_union_frac_sum[i] / nq).mean().item()), 4),
                    "union_per_group": [round(float(x), 4) for x in (self.grp_union_frac_sum[i] / nq)],
                    "opt_grp_avg": round(float((self.grp_opt_frac_sum[i] / nq).mean().item()), 4),
                    "union_avg_count": round(float((self.grp_union_cnt_sum[i] / nq).mean().item()), 1),
                }
                for i, tgt in enumerate(MASS_TARGETS)
            },
            "distance_mass_share": {
                name: (
                    round(float((self.dist_mass_sum[bi] / self.dist_q_cnt[bi]).mean().item()), 4)
                    if self.dist_q_cnt[bi] > 0 else None
                )
                for bi, (name, _, _) in enumerate(DIST_BUCKETS)
            },
            "far_>=2K_sparsity": (
                {
                    f"{int(tgt*100)}%": {
                        "head_frac": round(float((self.far2k_head_frac_sum[i] / self.far2k_q_cnt).mean().item()), 4),
                        "kvgroup_union_frac": round(float((self.far2k_grp_frac_sum[i] / self.far2k_q_cnt).mean().item()), 4),
                    }
                    for i, tgt in enumerate(MASS_TARGETS)
                }
                if self.far2k_q_cnt > 0 else None
            ),
            "far_>=8K_sparsity": (
                {
                    f"{int(tgt*100)}%": {
                        "head_frac": round(float((self.far8k_head_frac_sum[i] / self.far8k_q_cnt).mean().item()), 4),
                        "kvgroup_union_frac": round(float((self.far8k_grp_frac_sum[i] / self.far8k_q_cnt).mean().item()), 4),
                    }
                    for i, tgt in enumerate(MASS_TARGETS)
                }
                if self.far8k_q_cnt > 0 else None
            ),
            "needle_block_mass_at_tail": [
                {
                    "needle_block": int(nb),
                    "mean_over_heads": round(float((self.needle_mass_tail_sum[ni] / nt).mean().item()), 5),
                    "max_head_peak": round(float(self.needle_mass_tail_max[ni].max().item()), 4),
                }
                for ni, nb in enumerate(self.needle_blocks)
            ],
        }

        bound_summary = {}
        for name, st in self.bound_stats.items():
            qc = max(1.0, st["q_cnt"])
            fc = st["far2k_cnt"]
            ntot = st["needle_total"]
            bound_summary[name] = {
                "provable_skip_all": round(st["skip_all_sum"] / qc, 4),
                "provable_skip_far2k": round(st["skip_far2k_sum"] / fc, 4) if fc > 0 else None,
                "top5_mass": round(st["top5_mass_sum"] / qc, 4),
                "top10_mass": round(st["top10_mass_sum"] / qc, 4),
                "top20_mass": round(st["top20_mass_sum"] / qc, 4),
                "grp_top10_mass": round(st["grp_top10_mass_sum"] / qc, 4),
                "grp_top20_mass": round(st["grp_top20_mass_sum"] / qc, 4),
                "needle_top10_recall": round(st["needle_top10_hits"] / ntot, 4) if ntot > 0 else None,
            }

        quest_pages = {
            f"P={p}": (
                {k: round(v / st["cnt"], 4) for k, v in st.items() if k != "cnt"}
                if st["cnt"] > 0 else None
            )
            for p, st in self.quest_page_stats.items()
        }

        xattn_summary = {
            f"stride_{s}": (
                {k: round(v / st["cnt"], 4) for k, v in st.items() if k != "cnt"}
                if st["cnt"] > 0 else None
            )
            for s, st in self.xattn_stats.items()
        }

        kvq_summary = {
            k: round(sum(v) / len(v), 5) if v else None
            for k, v in self.kv_quant_stats.items()
        }

        return {
            "layer_idx": self.layer_idx,
            "gates": gate_summary,
            "blocks": block_summary,
            "bounds_B64": bound_summary,
            "quest_pages_top10": quest_pages,
            "xattention_kvgroup": xattn_summary,
            "kv_quant_sim": kvq_summary,
        }


def install_lfm3_hooks(model: Any, trackers: dict[int, GlobalLayerTracker], chunk_start_ref: list[int]):
    """Wrap forward() on the 6 global Lfm3Attention modules to record post-RoPE Q, K, V, gate on the fly."""
    originals = {}

    for layer_idx, tracker in trackers.items():
        attn_mod = model.model.layers[layer_idx].self_attn
        orig_forward = attn_mod.forward
        originals[layer_idx] = (attn_mod, orig_forward)

        def make_wrapped(mod, trk):
            def wrapped_forward(
                hidden_states,
                position_embeddings,
                attention_mask,
                past_key_values=None,
                **kwargs,
            ):
                # Mirror modeling_lfm3.py:242-273 exactly so we get post-RoPE Q, updated K/V, and gate
                input_shape = hidden_states.shape[:-1]
                hidden_shape = (*input_shape, -1, mod.head_dim)

                q_states = mod.q_norm(mod.q_proj(hidden_states).view(*hidden_shape)).transpose(1, 2)
                k_states = mod.k_norm(mod.k_proj(hidden_states).view(*hidden_shape)).transpose(1, 2)
                v_states = mod.v_proj(hidden_states).view(*hidden_shape).transpose(1, 2)

                cos, sin = position_embeddings
                # Exact FP32 RoPE matching modeling_lfm3.py:204-210
                cos_f = cos.unsqueeze(1).float()
                sin_f = sin.unsqueeze(1).float()
                qf, kf = q_states.float(), k_states.float()
                half = mod.head_dim // 2
                q_rot = (qf * cos_f + torch.cat((-qf[..., half:], qf[..., :half]), dim=-1) * sin_f).to(q_states.dtype)
                k_rot = (kf * cos_f + torch.cat((-kf[..., half:], kf[..., :half]), dim=-1) * sin_f).to(k_states.dtype)

                if past_key_values is not None:
                    k_full, v_full = past_key_values.update(k_rot, v_states, mod.layer_idx)
                else:
                    k_full, v_full = k_rot, v_states

                gate = torch.sigmoid(mod.gate_proj(hidden_states))  # (1, C, 16)

                # Record diagnostic metrics on the fly BEFORE attention output
                trk.record_chunk(q_rot, k_full, v_full, gate, chunk_start_ref[0])

                # Run standard SDPA (exact causal / mask)
                from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
                default_sdpa = ALL_ATTENTION_FUNCTIONS.get_interface("sdpa", None)
                attn_iface = ALL_ATTENTION_FUNCTIONS.get_interface(mod.config._attn_implementation, default_sdpa)
                attn_output, attn_weights = attn_iface(
                    mod,
                    q_rot,
                    k_full,
                    v_full,
                    attention_mask,
                    dropout=0.0,
                    scaling=mod.scaling,
                    sliding_window=mod.sliding_window,
                    **kwargs,
                )
                attn_output = (attn_output * gate.unsqueeze(-1)).reshape(*input_shape, -1).contiguous()
                attn_output = mod.o_proj(attn_output)
                return attn_output, attn_weights

            return wrapped_forward

        attn_mod.forward = make_wrapped(attn_mod, tracker)

    return originals


def restore_lfm3_hooks(originals: dict[int, tuple[Any, Any]]) -> None:
    for mod, orig_fn in originals.values():
        mod.forward = orig_fn


@torch.no_grad()
def run_one_prompt(
    model: Any,
    tokenizer: Any,
    bundle: PromptBundle,
    device: torch.device,
    chunk_size: int,
    gen_tokens: int,
) -> dict[str, Any]:
    from transformers.cache_utils import DynamicCache

    N = len(bundle.input_ids)
    sample_pos, tail_set = select_sample_positions(N, bundle.query_start_tok, n_body_samples=96, n_tail_samples=32)
    xattn_starts = select_xattn_tile_starts(N, bundle.query_start_tok, block_size=64)
    needle_blocks = [nd.block_64 for nd in bundle.needles]

    trackers = {
        idx: GlobalLayerTracker(
            layer_idx=idx,
            total_len=N,
            sample_positions=sample_pos,
            tail_set=tail_set,
            xattn_tile_starts=xattn_starts,
            needle_blocks=needle_blocks,
        )
        for idx in GLOBAL_LAYERS
    }
    chunk_start_ref = [0]
    originals = install_lfm3_hooks(model, trackers, chunk_start_ref)

    cache = DynamicCache(config=model.config)
    ids_all = torch.tensor([bundle.input_ids], dtype=torch.long, device=device)

    t0 = time.perf_counter()
    last_hidden = None
    try:
        for start in range(0, N, chunk_size):
            end = min(start + chunk_size, N)
            chunk_start_ref[0] = start
            pos_ids = torch.arange(start, end, dtype=torch.long, device=device).unsqueeze(0)
            out = model.model(
                input_ids=ids_all[:, start:end],
                position_ids=pos_ids,
                past_key_values=cache,
                use_cache=True,
            )
            last_hidden = out.last_hidden_state[:, -1:, :]
            if device.type == "mps":
                torch.mps.synchronize()
    finally:
        restore_lfm3_hooks(originals)

    prefill_s = time.perf_counter() - t0

    # Greedy decode check on the planted facts (no hooks active)
    generated_ids: list[int] = []
    next_tok = int(model.lm_head(last_hidden)[0, 0].argmax().item())
    generated_ids.append(next_tok)
    cur_pos = N
    eos_ids = model.config.eos_token_id
    if isinstance(eos_ids, int):
        eos_set = {eos_ids}
    elif isinstance(eos_ids, (list, tuple)):
        eos_set = set(eos_ids)
    else:
        eos_set = set()

    for _ in range(max(0, gen_tokens - 1)):
        if next_tok in eos_set:
            break
        tok_t = torch.tensor([[next_tok]], dtype=torch.long, device=device)
        pos_t = torch.tensor([[cur_pos]], dtype=torch.long, device=device)
        out = model.model(input_ids=tok_t, position_ids=pos_t, past_key_values=cache, use_cache=True)
        next_tok = int(model.lm_head(out.last_hidden_state[:, -1:, :])[0, 0].argmax().item())
        generated_ids.append(next_tok)
        cur_pos += 1

    gen_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    needle_hits = {nd.name: (nd.fact_value.lower() in gen_text.lower()) for nd in bundle.needles}

    layer_summaries = [trackers[idx].summarize() for idx in GLOBAL_LAYERS]

    del cache, ids_all, last_hidden
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()

    return {
        "kind": bundle.kind,
        "length": N,
        "chunk_size": chunk_size,
        "prefill_sec": round(prefill_s, 2),
        "prefill_tok_s": round(N / max(prefill_s, 1e-6), 1),
        "needles": [asdict(nd) for nd in bundle.needles],
        "needle_hits": needle_hits,
        "needle_recall": f"{sum(needle_hits.values())}/{len(needle_hits)}",
        "generated_answer": gen_text,
        "swap_after": get_swap_usage(),
        "layers": layer_summaries,
    }


def format_markdown_summary(report: dict[str, Any]) -> str:
    lines = [
        "# Step 0 BF16 Diagnostic Summary (LFM3-1.7B)",
        "",
        f"- Model: `{report['model_path']}` (`{report['dtype']}` on `{report['device']}`)",
        f"- Swap before: `{report['swap_before']}`",
        f"- Swap after:  `{report['swap_after']}`",
        "",
    ]
    for run in report["runs"]:
        lines.append(f"## {run['kind']} @ {run['length']} tokens (prefill {run['prefill_sec']}s = {run['prefill_tok_s']} tok/s, needle recall {run['needle_recall']})")
        lines.append(f"- Answer preview: `{run['generated_answer'][:180].replace(chr(10), ' ')}`")
        lines.append(f"- Swap: `{run['swap_after']}`")
        lines.append("")

        # 1. Gates table
        lines.append("### 1. Gates (raw vs relative `g/max_h`, per-token, 64-tile, KV-group)")
        lines.append("| Layer | Raw p50 | Rel<0.05 (tok) | Rel<0.10 (tok) | Rel<0.05 (tile64) | Rel<0.10 (KVgrp tok) | Rel<0.10 (KVgrp tile64) |")
        lines.append("|---:|---:|---:|---:|---:|---:|---:|")
        for ls in run["layers"]:
            g = ls["gates"]
            lines.append(
                f"| L{ls['layer_idx']:02d} | {g['raw_p10_p50_p90'][1]:.3f} | "
                f"{g['token_rel_below_avg']['<0.05']:.3f} | {g['token_rel_below_avg']['<0.10']:.3f} | "
                f"{g['tile64_rel_below_avg']['<0.05']:.3f} | {g['kvgroup_tok_rel_below_avg']['<0.10']:.3f} | "
                f"{g['kvgroup_tile64_rel_below_avg']['<0.10']:.3f} |"
            )
        lines.append("")

        # 2. Block sparsity (per-head vs KV-group union + distance)
        lines.append("### 2. 64-Token Block Sparsity (fraction of causal blocks for 90/95/99% mass)")
        lines.append("| Layer | Sink(B0) | Head 90/95/99% | KVgrp Union 90/95/99% | Far>=2K Union 95% | Far>=8K Union 95% | Mass <256 / 256-2K / 2K-8K / >=8K |")
        lines.append("|---:|---:|---|---|---:|---:|---|")
        for ls in run["layers"]:
            b = ls["blocks"]
            hf = b["per_head_frac_for_mass"]
            gf = b["per_kvgroup_union_frac_for_mass"]
            f2 = b["far_>=2K_sparsity"]["95%"]["kvgroup_union_frac"] if b["far_>=2K_sparsity"] else -1.0
            f8 = b["far_>=8K_sparsity"]["95%"]["kvgroup_union_frac"] if b["far_>=8K_sparsity"] else -1.0
            dm = b["distance_mass_share"]
            m_ge8 = (dm.get("far_8K_32K") or 0.0) + (dm.get("vfar_>=32K") or 0.0)
            lines.append(
                f"| L{ls['layer_idx']:02d} | {b['block0_sink_mass_avg']:.3f} | "
                f"{hf['90%']['avg']:.2f}/{hf['95%']['avg']:.2f}/{hf['99%']['avg']:.2f} | "
                f"{gf['90%']['union_avg']:.2f}/{gf['95%']['union_avg']:.2f}/{gf['99%']['union_avg']:.2f} | "
                f"{f2:.2f} | {f8:.2f} | "
                f"{(dm.get('local_<256') or 0):.2f}/{(dm.get('near_256_2K') or 0):.2f}/{(dm.get('mid_2K_8K') or 0):.2f}/{m_ge8:.2f} |"
            )
        lines.append("")

        # 3. Key bounds & XAttention (averaged over the 6 global layers)
        lines.append("### 3. Key Bounds (64-token blocks, averaged over 6 global layers)")
        lines.append("| Bound Method | ProvSkip(All) | ProvSkip(Far>=2K) | Top10% Mass | Top20% Mass | KVgrp Top10% | KVgrp Top20% | Needle Top10% Recall |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        bnames = list(run["layers"][0]["bounds_B64"].keys())
        for bn in bnames:
            vals = [ls["bounds_B64"][bn] for ls in run["layers"]]
            def avg_k(k):
                xs = [v[k] for v in vals if v[k] is not None]
                return sum(xs) / len(xs) if xs else -1.0
            lines.append(
                f"| `{bn}` | {avg_k('provable_skip_all'):.3f} | {avg_k('provable_skip_far2k'):.3f} | "
                f"{avg_k('top10_mass'):.3f} | {avg_k('top20_mass'):.3f} | "
                f"{avg_k('grp_top10_mass'):.3f} | {avg_k('grp_top20_mass'):.3f} | {avg_k('needle_top10_recall'):.3f} |"
            )
        lines.append("")

        # 4. XAttention & KV Quant summary (6-layer avg)
        lines.append("### 4. XAttention Proxy (per KV-group) & KV Quantization Simulation (6-layer avg)")
        for s_key in ("stride_8", "stride_16"):
            xs = [ls["xattention_kvgroup"][s_key] for ls in run["layers"] if ls["xattention_kvgroup"][s_key]]
            if xs:
                t10 = sum(x["top10"] for x in xs) / len(xs)
                t20 = sum(x["top20"] for x in xs) / len(xs)
                t30 = sum(x["top30"] for x in xs) / len(xs)
                t40 = sum(x["top40"] for x in xs) / len(xs)
                lines.append(f"- XAttention `{s_key}` mass captured: Top10%={t10:.3f}, Top20%={t20:.3f}, Top30%={t30:.3f}, Top40%={t40:.3f}")
        kv_list = [ls["kv_quant_sim"] for ls in run["layers"] if ls["kv_quant_sim"]["q8_cos"] is not None]
        if kv_list:
            def avg_kv(k): return sum(x[k] for x in kv_list) / len(kv_list)
            lines.append(
                f"- Outlier max/rms: K_nope={avg_kv('k_nope_outlier'):.2f}, K_rope={avg_kv('k_rope_outlier'):.2f}, V={avg_kv('v_outlier'):.2f}"
            )
            lines.append(
                f"- KV quant cos / rel_L2: Q8={avg_kv('q8_cos'):.5f}/{avg_kv('q8_rel_l2'):.4f} | "
                f"NaiveQ4={avg_kv('naive_q4_cos'):.5f}/{avg_kv('naive_q4_rel_l2'):.4f} | "
                f"KIVI-Q4={avg_kv('kivi_q4_cos'):.5f}/{avg_kv('kivi_q4_rel_l2'):.4f} | "
                f"Hadamard-Q4={avg_kv('hadamard_q4_cos'):.5f}/{avg_kv('hadamard_q4_rel_l2'):.4f}"
            )
        lines.append("")

    return "\n".join(lines) + "\n"


def run_dry_run_cpu() -> None:
    """Fast pure-CPU self-test verifying every tracker formula & math bound without touching GPU."""
    torch.manual_seed(0)
    N = 1024
    C = 256
    sample_pos, tail_set = select_sample_positions(N, query_start_tok=960, n_body_samples=16, n_tail_samples=16)
    xattn_starts = select_xattn_tile_starts(N, query_start_tok=960, block_size=64)
    trk = GlobalLayerTracker(
        layer_idx=2,
        total_len=N,
        sample_positions=sample_pos,
        tail_set=tail_set,
        xattn_tile_starts=xattn_starts,
        needle_blocks=[1, 5, 10, 14],
    )
    k_all = F.normalize(torch.randn(1, 4, N, 128), dim=-1) * math.sqrt(128)
    v_all = torch.randn(1, 4, N, 128)
    q_all = F.normalize(torch.randn(1, 16, N, 128), dim=-1) * math.sqrt(128)
    g_all = torch.sigmoid(torch.randn(1, N, 16) * 2.0 - 1.5)

    for start in range(0, N, C):
        end = start + C
        trk.record_chunk(q_all[:, :, start:end], k_all[:, :, :end], v_all[:, :, :end], g_all[:, start:end], start)

    s = trk.summarize()
    # Sanity checks: NoPE + RoPE indices partition 0..127 cleanly
    assert sorted(ROPE_IDX + NOPE_IDX) == list(range(128))
    assert len(set(ROPE_IDX) & set(NOPE_IDX)) == 0
    # Provable upper bounds must never be NaN and Top20 >= Top10 >= Top5
    for bn, bv in s["bounds_B64"].items():
        assert 0.0 <= bv["top5_mass"] <= bv["top10_mass"] + 1e-6 <= bv["top20_mass"] + 1e-6 <= 1.0001, (bn, bv)
    # Per-KV-group union fraction >= per-head average fraction
    for pct in ("90%", "95%", "99%"):
        assert s["blocks"]["per_kvgroup_union_frac_for_mass"][pct]["union_avg"] >= s["blocks"]["per_head_frac_for_mass"][pct]["avg"] - 1e-4
    # Hadamard Q8 cosine sim > 0.99
    assert s["kv_quant_sim"]["q8_cos"] > 0.99
    print("DRY-RUN CPU SELF-TEST PASSED! Sample summary keys:", list(s.keys()))
    print("  gate rel <0.10:", s["gates"]["token_rel_below_avg"]["<0.10"])
    print("  head 95% frac:", s["blocks"]["per_head_frac_for_mass"]["95%"]["avg"],
          "union 95% frac:", s["blocks"]["per_kvgroup_union_frac_for_mass"]["95%"]["union_avg"])
    print("  bounds top10:", {k: v["top10_mass"] for k, v in s["bounds_B64"].items()})
    print("  xattn stride_8:", s["xattention_kvgroup"]["stride_8"])
    print("  kv_quant:", s["kv_quant_sim"])


def main() -> None:
    ap = argparse.ArgumentParser(description="LFM3-1.7B BF16 long-context attention/gate/bound diagnostic")
    ap.add_argument("--model", type=str, default="models/LFM3-1.7B", help="Path to BF16 LFM3-1.7B checkpoint")
    ap.add_argument("--lengths", type=int, nargs="+", default=[8192, 32768], help="Context lengths to test")
    ap.add_argument("--kinds", type=str, nargs="+", default=["code_tool", "prose"], choices=["code_tool", "prose"])
    ap.add_argument("--chunk-size", type=int, default=512, help="Prefill chunk size (keeps RAM tiny)")
    ap.add_argument("--gen-tokens", type=int, default=48, help="Greedy decode tokens for needle check")
    ap.add_argument("--device", type=str, default="mps", choices=["mps", "cpu"])
    ap.add_argument("--time-budget-sec", type=float, default=780.0, help="Stop before starting next run if elapsed > budget")
    ap.add_argument("--out", type=str, default="co-lead-notes/diagnostic-bf16.json", help="Output JSON path")
    ap.add_argument("--summary", type=str, default="co-lead-notes/diagnostic-bf16.md", help="Output Markdown summary")
    ap.add_argument("--dry-run-cpu", action="store_true", help="Run fast pure-CPU synthetic unit test (no GPU, no model load)")
    args = ap.parse_args()

    if args.dry_run_cpu:
        run_dry_run_cpu()
        return

    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_start_all = time.perf_counter()
    swap_before = get_swap_usage()
    device = torch.device(args.device)
    print(f"Loading {args.model} in bfloat16 on {device} ... ({swap_before})", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        trust_remote_code=True,
        attn_implementation="sdpa",
    ).to(device)
    model.eval()
    print(f"Model loaded in {time.perf_counter() - t_start_all:.1f}s", flush=True)

    runs = []
    for length in args.lengths:
        for kind in args.kinds:
            elapsed = time.perf_counter() - t_start_all
            if elapsed > args.time_budget_sec:
                print(f"Stopping before {kind}@{length}: elapsed {elapsed:.0f}s > budget {args.time_budget_sec:.0f}s", flush=True)
                break
            print(f"\n=== Running {kind} @ {length} tokens (chunk_size={args.chunk_size}) ===", flush=True)
            bundle = build_retrieval_prompt(tokenizer, kind=kind, target_tokens=length)
            res = run_one_prompt(model, tokenizer, bundle, device=device, chunk_size=args.chunk_size, gen_tokens=args.gen_tokens)
            print(
                f"Done {kind}@{length} in {res['prefill_sec']}s ({res['prefill_tok_s']} tok/s) | "
                f"needle recall: {res['needle_recall']} | {res['swap_after']}",
                flush=True,
            )
            runs.append(res)

            # Save incremental results after every prompt so nothing is lost on timeout!
            report = {
                "model_path": args.model,
                "dtype": "bfloat16",
                "device": str(device),
                "swap_before": swap_before,
                "swap_after": get_swap_usage(),
                "total_elapsed_sec": round(time.perf_counter() - t_start_all, 1),
                "runs": runs,
            }
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(report, indent=2))
            Path(args.summary).write_text(format_markdown_summary(report))

    print(f"\nWrote {args.out} and {args.summary}. Total time: {time.perf_counter() - t_start_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
