# Lessons & Measured Hardware Facts (`lfm3-serve`, Apple M3 Mac15,3)

Concrete facts measured on this machine (Apple M3, 10 GPU cores, 16 GB unified RAM, macOS 26.6.2, Metal 4, AC power with fan) and traps caught while building custom kernels for `LiquidAI/LFM3-1.7B` at 262,144 context.

---

## 1. Measured Apple M3 Roofline (`probes/roofline/`)

- **Peak `simdgroup_matrix` (`8×8` MMA, sustained):**
  - `FP16 → FP32`: **`3.31 TFLOPS`**
  - `BF16 → FP32`: **`3.31 TFLOPS`** (identical to FP16)
  - `FP16 → FP16`: **`3.31 TFLOPS`** (M3 does **not** dual-issue FP16-accum MMA)
  - `BF16 → BF16`: **`2.95 TFLOPS`** (-11% slower than FP32 accum)
  - `FP32 → FP32`: **`1.66 TFLOPS`** (half rate)
- **Real tiled GEMM (`2048×7680×2048`):** `2.76 TFLOPS` (`FP16`/`BF16 → FP32`); `0.47 TFLOPS` (`FP32` register spills).
- **Uncacheable unified-memory bandwidth (`512 MiB` buffer, sustained):**
  - Streaming read: **`91.1 GB/s`**
  - Copy: **`86.6 GB/s`**
  - Random 4 KiB page read: **`93.1 GB/s`** (**zero random-page penalty** on M3 UMA).
- **Ridge point:** `3.31e12 / 91.1e9 = 36.3 FLOPs/byte`.
- **Metal memory caps:** `recommendedMaxWorkingSetSize = 12.71 GB`; max single buffer `9.53 GB`.
- **Hard dense GPU-only floor for LFM3-1.7B 262K prefill:** `2.4606e15 FLOPs / 3.31e12 = 12.4 min` (`10.8 min` global attention alone; `9.0 min` after skipping Layer 22 dead attention).

---

## 2. Verified Apple9 (M3) Metal Kernel Rules

1. **Verified `simdgroup_matrix<T, 8, 8>` hardware lane layout (`T ∈ {float, half}`, identical for both):**
   - Each lane `0..31` holds 2 consecutive columns `(col0, col0 + 1)` in the **same row**:
     ```metal
     row_in_8  = ((lane >> 1u) & 3u) | ((lane >> 2u) & 4u);
     col0_in_8 = ((lane & 1u) << 1u) | ((lane >> 1u) & 4u);
     ```
   - The 4 lanes sharing a row are connected by XOR masks **`1`** and **`8`**:
     ```metal
     v = max(v, simd_shuffle_xor(v, 1));
     v = max(v, simd_shuffle_xor(v, 8));
     ```
   - Accessing `.thread_elements()[0..1]` lets FlashAttention run **100% of online softmax (`max`, `exp2`, `sum`, `P` construction, and `O_acc` rescaling) in registers** — zero `S_sh` or `P_sh` threadgroup memory needed.
2. **`#pragma clang loop unroll(full)` is mandatory on `simdgroup_matrix` arrays:**
   - Indexing `Q_reg[16]` / `O_acc[16]` with a runtime loop variable caused LLVM AIR to spill fragments to thread-local stack memory (`0.94 TFLOPS`). Adding `#pragma clang loop unroll(full)` jumped throughput **3.04×** (`0.94 → 2.84 TFLOPS`).
3. **Keep threadgroup SRAM `<= 16 KB` for 2-TG/core occupancy:**
   - M3 has 32 KB threadgroup SRAM per GPU core. Crossing 16 KB drops occupancy from 2 TGs/core to 1 TG/core:
     - `A3` dual-tile `21.5 KB` slowed `10.05 → 11.59 ms`; reverting to `12.7 KB` + `uint4` loads hit **`8.67–8.84 ms` (Q8)**.
     - `A1-Q8` `KT=34` (`16.9 KB`) dropped `2.85 → 2.73 TFLOPS` vs exact `16.0 KB` (`K_sh[128][32]` 8 KB + `V_sh[32][128]` 8 KB = **`2.87 TFLOPS` alone / `2.86 TFLOPS` under 68 GB/s DRAM contention**).
4. **Avoid `simdgroup_load(..., transpose=true)` on K in hot loops:**
   - Pre-transposing K into `K_sh[128][32]` during Q8 dequantization (so `simdgroup_load` uses `transpose=false`) gained `+0.20 TFLOPS` (`2.66 → 2.86 TFLOPS`).
5. **Why GQA-4:1 shared-KV + direct Q8 beats MLX Steel on M3:**
   - Steel uses `BQ=32` FP16 (`32 FLOPs/byte` < M3's `36.3` ridge point), consuming ~81 GB/s of the 91 GB/s bus. Under 54.5 GB/s DRAM contention, Steel at 262K collapses **`-16.8%`** (`2.61 → 2.17 TFLOPS`), while cache-hot `N=1024` drops only `-1.5%`.
   - `A1-Q8` shares one 8-bit K+V load across all 4 Q-heads × 16 queries (`64` Q-rows = **`120.5 FLOPs/byte`**, 25 GB/s at 3.0 TF), holding **`2.86 TFLOPS` (`-0.4%` drop)** under 68.3 GB/s contention and eliminating `dequant_kv_q8` (`-0.82 GB` traffic and `-0.54 GB` temp buffer per layer/chunk).
6. **Late `uint4` software prefetch after softmax:**
   - Issuing next-block K/V `uint4` prefetches right after softmax (once `S_acc[4]` is dead) overlaps DRAM loads with all 64 `P × V` MMAs without raising peak register count.
7. **Always verify Metal syntax offline before burning GPU time:**
   - `xcrun metal -O3 -std=metal3.2 -Wall -Wextra -c ...` catches type, address-space, and warning bugs in <0.5 s on CPU. Note MLX passes `mx.int8` buffers as `device const int8_t*` (signed char), not `device const char*`.
8. **Threadgroup-uniform branches around `threadgroup_barrier` on tail tiles:**
   - In `A1-Q8`, checking `if (q_row_base + 8u <= M)` diverged across `sub=0` vs `sub=1` simdgroups whenever `8 <= M % 16 <= 15` (caught by `3000`-token check: `952 % 16 == 8`), causing a divergent `threadgroup_barrier` in the tail staging path. Fix: gate on the threadgroup-uniform condition `if (q_tile * 16u + 16u <= M)` and always include `M % 16 == 8` and `13` in parity tests.

---

## 3. Caught Traps & Invariants

1. **LFM3 Partial RoPE Layout (Global Layers `2, 6, 10, 14, 18, 22`):**
   - Zero-tail partial RoPE in FP32 rotates pairs `(i, i+64)` for `i = 0..31` and leaves dims `32..63` and `96..127` **unrotated** (`base = 1e6`). Sliding layers (`4, 8, 12, 16, 20`) use full RoPE (`base = 1e4`). Every attention kernel needs a parity test against this layout.
2. **MLX `ensure_row_contiguous=True` Slice-Copy Trap:**
   - MLX's default `KVCache` over-allocates and returns `keys[..., :offset, :]`, which is non-contiguous across the 4 KV heads. Setting `ensure_row_contiguous=True` on custom Metal kernels would copy the entire 3.2 GB KV cache on **every token**. Fix: pre-allocate fixed-capacity `(1, 4, capacity, 128)` backing buffers, pass explicit `(N, kv_stride=capacity)`, and set `ensure_row_contiguous=False` (making only the tiny `q` array contiguous).
3. **A3 Shared-Memory Aliasing with FP32 Queries:**
   - In `A3`, `my_p` (typed `T*`) overlapped `my_diag` (`my_s + 128`) whenever `T = float` (`256 × 4 B` vs `256 × 2 B`), corrupting rows 4–5 when `a.rope()` promoted `q` to FP32. Fix: guard all `attend_*` entrypoints by casting non-16-bit `q` to `mx.float16`, and include an explicit FP32 parity test case.
4. **FP16 vs BF16 with `QAD-Q4_0`:**
   - Exact QAD-Q4_0 weights in MLX FP16 match `llama.cpp` on **100%** of tested tokens (BF16 only 98.8%). Use FP16 as the primary compute dtype.
5. **Speculative Decoding Exact-Greedy Rule (`qmv` vs `qmm` 1-ULP ties):**
   - 24-layer O(1) rollback (`FixedGlobalKVCache` + `RollbackSWACache` + `RollbackConvCache`) is **bit-exact `0.0` diff** when comparing `M=8 → rollback(k)` against `batch M=k` (`k=4, 6`).
   - MLX's `QuantizedLinear` switches from `qmv` (`M <= 3`) to `qmm` (`M >= 4`), shifting FP16 logits by `~0.0156` (1 FP16 ULP). Greedy parity rule: outputs must be identical unless top-1 and top-2 differ by `<= FP16 rounding` (`<= 0.05`), in which case log the exact margin.
6. **Python `__call__` Patching in MLX:**
   - Setting `instance.__call__ = ...` does not fire in Python (`__call__` is looked up on the class). Patch `Attention.__call__` and `ShortConv._convolve_projected` on the classes and gate on cache type (`isinstance(cache, FixedGlobalKVCache)` / `RollbackConvCache`).
7. **Dead Output Skipping Ceiling (`engine/prompt.py`):**
   - Layer 22 is followed only by Layer 23 (`ShortConv`, `k=7`), so during prompt-only prefill Layer 22's attention, MLP, and Layer 23 are only needed for the last `KEEP = 8` tokens (saving 1/6 of all global attention FLOPs exactly). Layers `0..21` all feed Layer 22's K and V, so Layer 22 is the exact theoretical ceiling.

---

## 4. The Neural Engine (through Core ML)

Measured on this M3 with LFM3's own layers, 2,048 tokens at a time:

- MLP layers run at 7.0 TFLOPS alone (the GPU reaches about 2.75). With the GPU busy on attention it keeps 5.4.
- Attention blocks only reach 0.8 to 1.9 TFLOPS there. Keep global attention on the GPU.
- All local layers of one chunk take about 0.95 s. Copying between the chips takes about 45 ms per chunk.

Rules:

1. **Never use the built-in `silu` or `sigmoid`.** They are 3.7% off. Written with `exp` they are 0.05% off.
2. **Tiny products vanish.** Scale small values up before a matrix or a depthwise conv, when a norm right after it cancels the factor (32 for convs, 16 for attention output, 4 for the MLP). Without this, one layer was 10% off.
3. **One batch axis in `matmul`.** With two, the compiler refuses the model and silently falls back to the CPU. A sudden 5x slowdown is the sign. `probes/ane/where.py` shows where each operation runs.
4. **Core ML's Python wrapper returns 32-bit arrays,** even if the model declares 16-bit outputs. Cast them on arrival.
5. **Compile once** with `compile_model` and load the `.mlmodelc`. Loading drops from 26 s to about 1 s.
6. Sliding attention only needs distances between tokens. Saving its keys unrotated lets every chunk use the same RoPE table.
7. Compare saved states token by token. A kernel bug that broke 2 of 8 tokens never changed the text.

**Unpack 4-bit weights with 32-bit math, then round once.** `mx.dequantize` with 16-bit scales rounds once on the GPU but twice on the CPU, and then 5% of the weights are one step off. Quality was the same (KL about 1e-4 either way, same top token in 4 of 4 prompts), but a near tie can turn out differently, and two builds don't match.

## 5. Ideas we tested and dropped

| Idea | Result | Verdict |
|---|---|---|
| Skip heads whose gate is off | No head was ever under 10% of the token's largest gate (8K and 32K) | Dropped |
| Skip blocks while reading a prompt | A KV group needs 66 to 68% of the blocks for 95% of the weight | Dropped |
| Read only the best 10% of cache pages while writing | They hold 78 to 86% of the weight on text the model wrote itself | Dropped |
| 4-bit keys | KL 0.039 to 0.044 at 8K, top token 95% | Dropped |
| 4-bit values with 8-bit keys | KL 5.1e-3, top token 98.8%. Just misses the bar (5e-3 and 99%), would add about 13% speed | Parked |

Speed measured on small tests scaled up well: the prediction for a 16K prompt was 11.2 s, and the real run took 11.2 s.
Skip rates and quality don't scale like that. They were only measured up to 32K.
