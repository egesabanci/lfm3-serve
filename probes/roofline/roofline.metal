#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// ============================================================================
// 1. Sustained Peak simdgroup_matrix Microbenchmarks
//    Uses 4x2 = 8 independent 8x8 accumulators per simdgroup (64x16 tile).
//    Reloads one A/B pair from threadgroup memory every 16 MMAs using a
//    runtime loop index so the compiler cannot hoist or fold the loop,
//    while keeping >99% of cycles on pure simdgroup_multiply_accumulate.
// ============================================================================

template <typename InT, typename AccT>
inline void peak_mma_impl(
    device const InT* init_buf,
    device float* out_buf,
    constant uint& inner_iters,
    uint tid_in_tg,
    uint simd_id,
    uint tg_id,
    uint simds_per_tg,
    threadgroup InT* smem
) {
    // Load 8 small 8x8 tiles (512 elements) into threadgroup SRAM from runtime device buffer.
    // Values are small alternating +/- so accumulators stay bounded (no Inf/NaN in FP16/BF16).
    uint base_off = (tg_id & 7u) * 512u;
    for (uint i = tid_in_tg; i < 512u; i += simds_per_tg * 32u) {
        smem[i] = init_buf[base_off + i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_matrix<InT, 8, 8> a0, a1, a2, a3;
    simdgroup_matrix<InT, 8, 8> b0, b1;
    simdgroup_matrix<AccT, 8, 8> c00, c01, c10, c11, c20, c21, c30, c31;

    simdgroup_load(a0, smem + 0 * 64, 8);
    simdgroup_load(a1, smem + 1 * 64, 8);
    simdgroup_load(a2, smem + 2 * 64, 8);
    simdgroup_load(a3, smem + 3 * 64, 8);
    simdgroup_load(b0, smem + 4 * 64, 8);
    simdgroup_load(b1, smem + 5 * 64, 8);

    c00 = make_filled_simdgroup_matrix<AccT, 8, 8>(AccT(0));
    c01 = make_filled_simdgroup_matrix<AccT, 8, 8>(AccT(0));
    c10 = make_filled_simdgroup_matrix<AccT, 8, 8>(AccT(0));
    c11 = make_filled_simdgroup_matrix<AccT, 8, 8>(AccT(0));
    c20 = make_filled_simdgroup_matrix<AccT, 8, 8>(AccT(0));
    c21 = make_filled_simdgroup_matrix<AccT, 8, 8>(AccT(0));
    c30 = make_filled_simdgroup_matrix<AccT, 8, 8>(AccT(0));
    c31 = make_filled_simdgroup_matrix<AccT, 8, 8>(AccT(0));

    // Each iteration executes 32 simdgroup_multiply_accumulate ops = 32 * 1024 = 32,768 FLOPs/simdgroup.
    for (uint it = 0; it < inner_iters; ++it) {
        // Reload b0/b1 from rotating offsets so the loop body depends on `it`.
        uint r0 = (4u + (it & 3u)) * 64u;
        uint r1 = (4u + ((it + 1u) & 3u)) * 64u;
        simdgroup_load(b0, smem + r0, 8);
        simdgroup_load(b1, smem + r1, 8);

        // 4 unrolled passes x 8 MMAs = 32 MMAs
        for (uint u = 0; u < 4; ++u) {
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
            simdgroup_multiply_accumulate(c20, a2, b0, c20);
            simdgroup_multiply_accumulate(c21, a2, b1, c21);
            simdgroup_multiply_accumulate(c30, a3, b0, c30);
            simdgroup_multiply_accumulate(c31, a3, b1, c31);
        }
    }

    // Store all 8 accumulators into threadgroup scratch and reduce to 1 float/simdgroup
    // so EVERY accumulator is live and cannot be eliminated.
    threadgroup AccT* out_smem = reinterpret_cast<threadgroup AccT*>(smem + 512);
    threadgroup AccT* my_out = out_smem + simd_id * 64;
    simdgroup_store(c00, my_out, 8);
    float acc = float(my_out[(tid_in_tg & 31u) * 2]) + float(my_out[(tid_in_tg & 31u) * 2 + 1]);
    simdgroup_store(c01, my_out, 8);
    acc += float(my_out[(tid_in_tg & 31u) * 2]) + float(my_out[(tid_in_tg & 31u) * 2 + 1]);
    simdgroup_store(c10, my_out, 8);
    acc += float(my_out[(tid_in_tg & 31u) * 2]) + float(my_out[(tid_in_tg & 31u) * 2 + 1]);
    simdgroup_store(c11, my_out, 8);
    acc += float(my_out[(tid_in_tg & 31u) * 2]) + float(my_out[(tid_in_tg & 31u) * 2 + 1]);
    simdgroup_store(c20, my_out, 8);
    acc += float(my_out[(tid_in_tg & 31u) * 2]) + float(my_out[(tid_in_tg & 31u) * 2 + 1]);
    simdgroup_store(c21, my_out, 8);
    acc += float(my_out[(tid_in_tg & 31u) * 2]) + float(my_out[(tid_in_tg & 31u) * 2 + 1]);
    simdgroup_store(c30, my_out, 8);
    acc += float(my_out[(tid_in_tg & 31u) * 2]) + float(my_out[(tid_in_tg & 31u) * 2 + 1]);
    simdgroup_store(c31, my_out, 8);
    acc += float(my_out[(tid_in_tg & 31u) * 2]) + float(my_out[(tid_in_tg & 31u) * 2 + 1]);

    acc = simd_sum(acc);
    if ((tid_in_tg & 31u) == 0u) {
        out_buf[tg_id * simds_per_tg + simd_id] = acc;
    }
}

kernel void peak_mma_fp16_fp16(
    device const half* init_buf [[buffer(0)]],
    device float* out_buf [[buffer(1)]],
    constant uint& inner_iters [[buffer(2)]],
    uint tid_in_tg [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    threadgroup half smem[512 + 8 * 64];
    peak_mma_impl<half, half>(init_buf, out_buf, inner_iters, tid_in_tg, simd_id, tg_id, simds_per_tg, smem);
}

kernel void peak_mma_fp16_fp32(
    device const half* init_buf [[buffer(0)]],
    device float* out_buf [[buffer(1)]],
    constant uint& inner_iters [[buffer(2)]],
    uint tid_in_tg [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    threadgroup half smem[512 + 8 * 128]; // extra room for float out_smem
    peak_mma_impl<half, float>(init_buf, out_buf, inner_iters, tid_in_tg, simd_id, tg_id, simds_per_tg, smem);
}

kernel void peak_mma_bf16_fp32(
    device const bfloat* init_buf [[buffer(0)]],
    device float* out_buf [[buffer(1)]],
    constant uint& inner_iters [[buffer(2)]],
    uint tid_in_tg [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    threadgroup bfloat smem[512 + 8 * 128];
    peak_mma_impl<bfloat, float>(init_buf, out_buf, inner_iters, tid_in_tg, simd_id, tg_id, simds_per_tg, smem);
}

kernel void peak_mma_bf16_bf16(
    device const bfloat* init_buf [[buffer(0)]],
    device float* out_buf [[buffer(1)]],
    constant uint& inner_iters [[buffer(2)]],
    uint tid_in_tg [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    threadgroup bfloat smem[512 + 8 * 64];
    peak_mma_impl<bfloat, bfloat>(init_buf, out_buf, inner_iters, tid_in_tg, simd_id, tg_id, simds_per_tg, smem);
}

kernel void peak_mma_fp32_fp32(
    device const float* init_buf [[buffer(0)]],
    device float* out_buf [[buffer(1)]],
    constant uint& inner_iters [[buffer(2)]],
    uint tid_in_tg [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    threadgroup float smem[512 + 8 * 64];
    peak_mma_impl<float, float>(init_buf, out_buf, inner_iters, tid_in_tg, simd_id, tg_id, simds_per_tg, smem);
}

// ============================================================================
// 2. Real Tiled GEMM at LFM3 MLP Shape: C[M, N] = A[M, K] * B[K, N]
//    M = 2048, N = 7680, K = 2048 (row-major A, row-major B, row-major C)
//    Tile: BM = 64, BN = 64, BK = 32, 4 simdgroups (2x2), each computes 32x32
//    using 4x4 = 16 simdgroup_matrix<float, 8, 8> accumulators!
// ============================================================================

struct GemmParams {
    uint M;
    uint N;
    uint K;
};

template <typename InT, typename OutT>
inline void gemm_tiled_impl(
    device const InT* A,
    device const InT* B,
    device OutT* C,
    constant GemmParams& p,
    uint tid,
    uint simd_id,
    uint2 tgid,
    threadgroup InT* As,
    threadgroup InT* Bs
) {
    constexpr uint BM = 64;
    constexpr uint BN = 64;
    constexpr uint BK = 32;
    // Pad strides by 8 to minimize threadgroup bank conflicts
    constexpr uint SA_STRIDE = BK + 8;
    constexpr uint SB_STRIDE = BN + 8;

    uint row_base = tgid.y * BM;
    uint col_base = tgid.x * BN;

    uint sg_row = (simd_id >> 1) * 32; // 0 or 32
    uint sg_col = (simd_id & 1) * 32;  // 0 or 32

    simdgroup_matrix<float, 8, 8> acc[4][4];
    for (uint i = 0; i < 4; ++i)
        for (uint j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0; k0 < p.K; k0 += BK) {
        // 128 threads load BM*BK = 2048 elements of A (16 elems/thread)
        // and BK*BN = 2048 elements of B (16 elems/thread).
        // Each row of A tile has 32 elems -> 8 threads per row, 4 elems/thread.
        for (uint idx = tid * 4; idx < BM * BK; idx += 128 * 4) {
            uint r = idx / BK;
            uint c = idx % BK;
            uint gr = row_base + r;
            uint gc = k0 + c;
            device const InT* src = A + gr * p.K + gc;
            threadgroup InT* dst = As + r * SA_STRIDE + c;
            dst[0] = src[0];
            dst[1] = src[1];
            dst[2] = src[2];
            dst[3] = src[3];
        }
        for (uint idx = tid * 4; idx < BK * BN; idx += 128 * 4) {
            uint r = idx / BN;
            uint c = idx % BN;
            uint gr = k0 + r;
            uint gc = col_base + c;
            device const InT* src = B + gr * p.N + gc;
            threadgroup InT* dst = Bs + r * SB_STRIDE + c;
            dst[0] = src[0];
            dst[1] = src[1];
            dst[2] = src[2];
            dst[3] = src[3];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_matrix<InT, 8, 8> a_frag[4];
            simdgroup_matrix<InT, 8, 8> b_frag[4];
            for (uint i = 0; i < 4; ++i)
                simdgroup_load(a_frag[i], As + (sg_row + i * 8) * SA_STRIDE + kk, SA_STRIDE);
            for (uint j = 0; j < 4; ++j)
                simdgroup_load(b_frag[j], Bs + kk * SB_STRIDE + (sg_col + j * 8), SB_STRIDE);

            for (uint i = 0; i < 4; ++i)
                for (uint j = 0; j < 4; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], a_frag[i], b_frag[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store C via float staging in threadgroup memory if OutT != float, or directly if OutT == float
    for (uint i = 0; i < 4; ++i) {
        for (uint j = 0; j < 4; ++j) {
            simdgroup_store(acc[i][j], C + (row_base + sg_row + i * 8) * p.N + (col_base + sg_col + j * 8), p.N);
        }
    }
}

kernel void gemm_fp16_fp32(
    device const half* A [[buffer(0)]],
    device const half* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    threadgroup half As[64 * 40];
    threadgroup half Bs[32 * 72];
    gemm_tiled_impl<half, float>(A, B, C, p, tid, simd_id, tgid, As, Bs);
}

kernel void gemm_bf16_fp32(
    device const bfloat* A [[buffer(0)]],
    device const bfloat* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    threadgroup bfloat As[64 * 40];
    threadgroup bfloat Bs[32 * 72];
    gemm_tiled_impl<bfloat, float>(A, B, C, p, tid, simd_id, tgid, As, Bs);
}

kernel void gemm_fp32_fp32(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    threadgroup float As[64 * 40];
    threadgroup float Bs[32 * 72];
    gemm_tiled_impl<float, float>(A, B, C, p, tid, simd_id, tgid, As, Bs);
}

// ============================================================================
// 3. Memory Bandwidth Microbenchmarks (512 MB buffer >> 16 MB M3 SLC)
// ============================================================================

// Pure streaming read (float4 = 16 bytes/load, 4x unrolled grid-stride)
kernel void bw_read_float4(
    device const float4* src [[buffer(0)]],
    device float4* sink [[buffer(1)]],
    constant uint& n_vec4 [[buffer(2)]],
    uint gid [[thread_position_in_grid]],
    uint gsize [[threads_per_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]]
) {
    float4 s0 = float4(0.0f);
    float4 s1 = float4(0.0f);
    float4 s2 = float4(0.0f);
    float4 s3 = float4(0.0f);

    uint stride = gsize * 4u;
    uint idx = gid;
    for (; idx + 3u * gsize < n_vec4; idx += stride) {
        s0 += src[idx];
        s1 += src[idx + gsize];
        s2 += src[idx + 2u * gsize];
        s3 += src[idx + 3u * gsize];
    }
    for (; idx < n_vec4; idx += gsize) {
        s0 += src[idx];
    }

    float4 tot = (s0 + s1) + (s2 + s3);
    float v = simd_sum(tot.x + tot.y + tot.z + tot.w);
    threadgroup float tg_sums[32];
    uint sg_id = tid >> 5;
    if ((tid & 31u) == 0u) tg_sums[sg_id] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float final_s = 0.0f;
        for (uint i = 0; i < 8u; ++i) final_s += tg_sums[i];
        sink[tg_id] = float4(final_s);
    }
}

// Streaming read + write copy (256 MB -> 256 MB = 512 MB total DRAM traffic)
kernel void bw_copy_float4(
    device const float4* src [[buffer(0)]],
    device float4* dst [[buffer(1)]],
    constant uint& n_vec4 [[buffer(2)]],
    uint gid [[thread_position_in_grid]],
    uint gsize [[threads_per_grid]]
) {
    for (uint idx = gid; idx < n_vec4; idx += gsize) {
        dst[idx] = src[idx];
    }
}

// Paged random-order 4 KiB page read (models Quest sparse KV decode!)
// Each threadgroup (256 threads) reads one 4 KiB page (256 float4s = 1 float4/thread)
// or 4 pages (16 KiB) per threadgroup from a shuffled page index table over 512 MB.
kernel void bw_paged_read_4k(
    device const float4* pool [[buffer(0)]],
    device const uint* page_ids [[buffer(1)]],
    device float* sink [[buffer(2)]],
    constant uint& pages_per_tg [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]]
) {
    float4 acc = float4(0.0f);
    uint base_p = tg_id * pages_per_tg;
    for (uint p = 0; p < pages_per_tg; ++p) {
        uint pid = page_ids[base_p + p];
        // 4 KiB = 256 float4s
        acc += pool[pid * 256u + tid];
    }
    float v = simd_sum(acc.x + acc.y + acc.z + acc.w);
    threadgroup float tg_sums[8];
    if ((tid & 31u) == 0u) tg_sums[tid >> 5] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float s = 0.0f;
        for (uint i = 0; i < 8u; ++i) s += tg_sums[i];
        sink[tg_id] = s;
    }
}
