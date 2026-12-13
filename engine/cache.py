"""Fixed-capacity tri-hybrid cache with 8-bit global KV and O(1) zero-replay rollback for LFM3-1.7B.

Three layer cache classes matching LFM3's 24-layer skeleton:
  - FixedGlobalKVCache (6 layers): pre-allocated `(1, 4, capacity, 128)` in Q8 (int8 + fp16 group-32 scales,
    1.71 GB @ 262K) or FP16 (3.22 GB @ 262K). Zero-copy strided reads for A2 (M=1) and A3 (M=2..8);
    O(1) rollback (`offset = target`).
  - RollbackSWACache (5 layers, W=256): keeps last <= 255 tokens in temporal order (2.62 MB total);
    zero-replay exact rollback after M-token speculative verify.
  - RollbackConvCache (13 layers, k=7): keeps last 6 Bx tokens (0.32 MB total); saves the 6+M Bx buffer
    during verify so accepting `k` tokens restores the exact conv state in O(1) with zero replay.
"""

from __future__ import annotations

import os

import mlx.core as mx

from engine.kernels_attn import AttnKernels, get_attn_kernels


class FixedGlobalKVCache:
    """Fixed-capacity global KV cache (8-bit Q8 or 16-bit FP16/BF16) for LFM3's 6 global layers."""

    def __init__(
        self,
        capacity: int,
        kv_bits: int = 8,
        dtype=mx.float16,
        n_kv_heads: int = 4,
        head_dim: int = 128,
        kernels: AttnKernels | None = None,
        use_a1: bool | None = None,
    ) -> None:
        assert kv_bits in (8, 16), f"Unsupported kv_bits={kv_bits}"
        self.capacity = int(capacity)
        self.kv_bits = int(kv_bits)
        self.dtype = dtype
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.kernels = kernels or get_attn_kernels()
        self.use_a1 = (os.environ.get("LFM3_USE_STEEL", "0") != "1") if use_a1 is None else bool(use_a1)
        self.offset = 0

        if self.kv_bits == 8:
            self.k_q = mx.zeros((1, n_kv_heads, self.capacity, head_dim), dtype=mx.int8)
            self.v_q = mx.zeros((1, n_kv_heads, self.capacity, head_dim), dtype=mx.int8)
            self.k_s = mx.zeros((1, n_kv_heads, self.capacity, head_dim // 32), dtype=mx.float16)
            self.v_s = mx.zeros((1, n_kv_heads, self.capacity, head_dim // 32), dtype=mx.float16)
            self.keys = None
            self.values = None
        else:
            self.keys = mx.zeros((1, n_kv_heads, self.capacity, head_dim), dtype=dtype)
            self.values = mx.zeros((1, n_kv_heads, self.capacity, head_dim), dtype=dtype)
            self.k_q = self.v_q = self.k_s = self.v_s = None

    def make_mask(self, N: int, return_array: bool = False, window_size=None):
        return None if N == 1 else "causal"

    def append(self, k: mx.array, v: mx.array) -> int:
        """Append (1, 4, L, 128) K and V in-place into fixed-capacity buffer; returns new offset."""
        L = int(k.shape[2])
        prev = self.offset
        end = prev + L
        if end > self.capacity:
            raise RuntimeError(f"FixedGlobalKVCache overflow: {end} > capacity {self.capacity}")

        if self.kv_bits == 8:
            kq, ks = self.kernels.quantize_chunk_q8(k)
            vq, vs = self.kernels.quantize_chunk_q8(v)
            self.k_q[..., prev:end, :] = kq
            self.k_s[..., prev:end, :] = ks
            self.v_q[..., prev:end, :] = vq
            self.v_s[..., prev:end, :] = vs
        else:
            self.keys[..., prev:end, :] = k
            self.values[..., prev:end, :] = v

        self.offset = end
        return end

    def attend(self, q: mx.array, scale: float, mask=None) -> mx.array:
        """Dispatch attention: A2 (M=1), A3 (2<=M<=8), or stock MLX Steel (M>8)."""
        M = int(q.shape[2])
        n = self.offset
        if 1 <= M <= 8:
            if self.kv_bits == 8:
                return self.kernels.attend_q8(
                    q, self.k_q, self.k_s, self.v_q, self.v_s,
                    n=n, kv_stride=self.capacity, scale=scale,
                )
            return self.kernels.attend_16b(
                q, self.keys, self.values,
                n=n, kv_stride=self.capacity, scale=scale,
            )

        # Prompt chunk (M > 8): use direct-Q8 A1-Q8 by default (easy switch back via use_a1=False or LFM3_USE_STEEL=1)
        if self.kv_bits == 8:
            if self.use_a1:
                return self.kernels.attend_prefill_q8(
                    q, self.k_q, self.k_s, self.v_q, self.v_s,
                    n=n, kv_stride=self.capacity, scale=scale, causal=(mask != False),
                )
            k_full = self.kernels.dequant_kv_q8(self.k_q, self.k_s, n=n, kv_stride=self.capacity, out_dtype=q.dtype)
            v_full = self.kernels.dequant_kv_q8(self.v_q, self.v_s, n=n, kv_stride=self.capacity, out_dtype=q.dtype)
        else:
            k_full = self.keys[..., :n, :]
            v_full = self.values[..., :n, :]
        return mx.fast.scaled_dot_product_attention(q, k_full, v_full, scale=scale, mask="causal")

    def rollback_to(self, target_offset: int) -> None:
        assert 0 <= target_offset <= self.offset
        self.offset = target_offset

    def fill_synthetic(self, depth: int) -> None:
        """Fill [0..depth) with synthetic random KV for bench/quick.py without allocating extra copies."""
        assert 0 <= depth <= self.capacity
        if depth > 0:
            if self.kv_bits == 8:
                # Directly fill int8 + fp16 scales at target depth (fast & tiny memory!)
                self.k_q[..., :depth, :] = mx.random.randint(-100, 100, (1, self.n_kv_heads, depth, self.head_dim), dtype=mx.int8)
                self.v_q[..., :depth, :] = mx.random.randint(-100, 100, (1, self.n_kv_heads, depth, self.head_dim), dtype=mx.int8)
                self.k_s[..., :depth, :] = mx.full((1, self.n_kv_heads, depth, self.head_dim // 32), 0.005, dtype=mx.float16)
                self.v_s[..., :depth, :] = mx.full((1, self.n_kv_heads, depth, self.head_dim // 32), 0.005, dtype=mx.float16)
            else:
                self.keys[..., :depth, :] = (mx.random.normal((1, self.n_kv_heads, depth, self.head_dim)) * 0.25).astype(self.dtype)
                self.values[..., :depth, :] = (mx.random.normal((1, self.n_kv_heads, depth, self.head_dim)) * 0.25).astype(self.dtype)
        self.offset = depth

    @property
    def state(self):
        if self.kv_bits == 8:
            return [self.k_q, self.k_s, self.v_q, self.v_s]
        return [self.keys, self.values]

    def size(self) -> int:
        return self.offset


class RollbackSWACache:
    """Sliding-window KV cache (W=256) with exact O(1) zero-replay rollback after M-token verify."""

    def __init__(self, window_size: int = 256) -> None:
        self.window_size = int(window_size)
        self.keep_past = self.window_size - 1  # 255 past tokens + current token = 256 window
        self.keys: mx.array | None = None
        self.values: mx.array | None = None
        self.offset = 0
        # Saved during verify for exact zero-replay rollback
        self._last_prev_len = 0
        self._last_prev_offset = 0
        self._last_full_k: mx.array | None = None
        self._last_full_v: mx.array | None = None

    def make_mask(self, N: int, return_array: bool = False, window_size=None):
        if N == 1:
            return None
        prev_len = 0 if self.keys is None else int(self.keys.shape[2])
        total = prev_len + N
        rinds = mx.arange(total)[None, :]
        linds = mx.arange(prev_len, total)[:, None]
        return (linds >= rinds) & (linds < rinds + self.window_size)

    def update_and_fetch(self, keys: mx.array, values: mx.array) -> tuple[mx.array, mx.array]:
        S = int(keys.shape[2])
        prev_len = 0 if self.keys is None else int(self.keys.shape[2])
        self._last_prev_len = prev_len
        self._last_prev_offset = self.offset

        if self.keys is None:
            full_k, full_v = keys, values
        else:
            full_k = mx.concatenate([self.keys, keys], axis=2)
            full_v = mx.concatenate([self.values, values], axis=2)

        self._last_full_k = full_k
        self._last_full_v = full_v
        self.offset += S

        if full_k.shape[2] > self.keep_past:
            self.keys = full_k[:, :, -self.keep_past :, :]
            self.values = full_v[:, :, -self.keep_past :, :]
        else:
            self.keys = full_k
            self.values = full_v
        return full_k, full_v

    def rollback_accepted(self, n_accepted: int) -> None:
        """Keep exactly `n_accepted` tokens from the last update_and_fetch call (zero replay!)."""
        assert self._last_full_k is not None and n_accepted >= 1
        end = self._last_prev_len + n_accepted
        start = max(0, end - self.keep_past)
        self.keys = self._last_full_k[:, :, start:end, :]
        self.values = self._last_full_v[:, :, start:end, :]
        self.offset = self._last_prev_offset + n_accepted

    @property
    def state(self):
        return [self.keys, self.values] if self.keys is not None else []

    def size(self) -> int:
        return 0 if self.keys is None else int(self.keys.shape[2])


class RollbackConvCache:
    """ShortConv 6-token cache with exact O(1) zero-replay rollback after M-token verify."""

    def __init__(self, l_cache: int = 7) -> None:
        self.l_cache = int(l_cache)
        self.n_keep = self.l_cache - 1  # 6
        self._arr: mx.array | None = None
        self.left_padding = None
        self.lengths = None
        self.offset = 0
        self._last_prev_offset = 0
        self._last_bx: mx.array | None = None  # shape (1, 6 + M, 2048)

    def __getitem__(self, idx: int):
        assert idx == 0
        return self._arr

    def __setitem__(self, idx: int, val):
        assert idx == 0
        self._arr = val

    def make_mask(self, N: int):
        return None

    def advance(self, n: int) -> None:
        self._last_prev_offset = self.offset
        self.offset += int(n)

    def record_bx(self, bx_concat: mx.array) -> None:
        """Store the concatenated [old_state (6), new_bx (M)] buffer for exact O(1) rollback."""
        self._last_bx = bx_concat

    def rollback_accepted(self, n_accepted: int) -> None:
        """Keep exactly `n_accepted` tokens from the last forward pass (zero replay!)."""
        assert self._last_bx is not None and n_accepted >= 1
        self._arr = self._last_bx[:, n_accepted : n_accepted + self.n_keep, :]
        self.offset = self._last_prev_offset + n_accepted

    @property
    def state(self):
        return [self._arr] if self._arr is not None else []

    def size(self) -> int:
        return self.offset


def rollback_hybrid_cache(cache: list, prev_offset: int, n_accepted: int) -> None:
    """Roll back ALL 24 layers of an LFM3 hybrid cache to `prev_offset + n_accepted` in O(1)."""
    target_offset = prev_offset + n_accepted
    for c in cache:
        if isinstance(c, FixedGlobalKVCache):
            c.rollback_to(target_offset)
        elif isinstance(c, RollbackSWACache):
            c.rollback_accepted(n_accepted)
        elif isinstance(c, RollbackConvCache):
            c.rollback_accepted(n_accepted)
        else:
            raise TypeError(f"Unsupported cache type for rollback: {type(c)}")
