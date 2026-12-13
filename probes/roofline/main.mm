#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

struct GemmParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
};

static uint16_t float_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    // round to nearest even
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

static float bf16_to_float(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static uint16_t float_to_fp16(float f) {
    __fp16 h = static_cast<__fp16>(f);
    uint16_t u;
    memcpy(&u, &h, 2);
    return u;
}

static float fp16_to_float(uint16_t u) {
    __fp16 h;
    memcpy(&h, &u, 2);
    return static_cast<float>(h);
}

static id<MTLComputePipelineState> make_pipeline(id<MTLDevice> dev, id<MTLLibrary> lib, const char* name) {
    NSError* err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    if (!fn) {
        fprintf(stderr, "ERROR: Metal function '%s' not found\n", name);
        return nil;
    }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        fprintf(stderr, "ERROR: pipeline '%s' failed: %s\n", name, [[err localizedDescription] UTF8String]);
        return nil;
    }
    return pso;
}

struct TimingResult {
    double first_gpu_s;
    double sustained_gpu_s;
    double sustained_wall_s;
    int batches;
    int dispatches_per_batch;
};

// Runs warmup, then sustained command buffers for target_seconds (default ~3.0s).
// Each command buffer packs `dispatches_per_cb` kernel dispatches back-to-back with no CPU gap.
static TimingResult run_sustained(
    id<MTLCommandQueue> queue,
    int dispatches_per_cb,
    double target_seconds,
    void (^encode_one)(id<MTLComputeCommandEncoder>)
) {
    // Warmup 1 CB
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        encode_one(enc);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }

    // Calibrate 1 CB time
    double first_gpu_s = 0.0;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        for (int i = 0; i < dispatches_per_cb; ++i) encode_one(enc);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        first_gpu_s = cb.GPUEndTime - cb.GPUStartTime;
    }

    int num_cbs = std::max(3, static_cast<int>(std::ceil(target_seconds / std::max(first_gpu_s, 1e-4))));
    // Double-buffer submission (in-flight depth 2) so GPU stays 100% saturated across CBs.
    auto wall_t0 = std::chrono::steady_clock::now();
    double sum_gpu_s = 0.0;
    std::vector<id<MTLCommandBuffer>> cbs;
    cbs.reserve(num_cbs);

    @autoreleasepool {
        for (int b = 0; b < num_cbs; ++b) {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (int i = 0; i < dispatches_per_cb; ++i) encode_one(enc);
            [enc endEncoding];
            [cb commit];
            cbs.push_back(cb);
            if (b >= 2) {
                [cbs[b - 2] waitUntilCompleted];
            }
        }
        for (int b = std::max(0, num_cbs - 2); b < num_cbs; ++b) {
            [cbs[b] waitUntilCompleted];
        }
        for (id<MTLCommandBuffer> cb : cbs) {
            sum_gpu_s += (cb.GPUEndTime - cb.GPUStartTime);
        }
    }
    auto wall_t1 = std::chrono::steady_clock::now();
    double wall_s = std::chrono::duration<double>(wall_t1 - wall_t0).count();

    return {first_gpu_s, sum_gpu_s, wall_s, num_cbs, dispatches_per_cb};
}

int main(int argc, char** argv) {
    @autoreleasepool {
        double target_sec = 2.5;
        if (argc > 1) target_sec = atof(argv[1]);

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            fprintf(stderr, "No Metal device found\n");
            return 1;
        }
        id<MTLCommandQueue> queue = [dev newCommandQueue];

        // Load metallib next to binary or in current directory
        NSError* err = nil;
        NSString* libPath = @"roofline.metallib";
        if (![[NSFileManager defaultManager] fileExistsAtPath:libPath]) {
            NSString* exeDir = [[[NSString stringWithUTF8String:argv[0]] stringByDeletingLastPathComponent] stringByAppendingPathComponent:@"roofline.metallib"];
            libPath = exeDir;
        }
        NSURL* libURL = [NSURL fileURLWithPath:libPath];
        id<MTLLibrary> lib = [dev newLibraryWithURL:libURL error:&err];
        if (!lib) {
            fprintf(stderr, "Failed to load %s: %s\n", [libPath UTF8String], [[err localizedDescription] UTF8String]);
            return 1;
        }

        printf("=== Apple Silicon Metal Roofline Probe ===\n");
        printf("GPU Name:                     %s\n", [[dev name] UTF8String]);
        printf("Unified Memory:               %s\n", dev.hasUnifiedMemory ? "YES" : "NO");
        printf("recommendedMaxWorkingSetSize: %.2f GiB (%.2f GB)\n",
               dev.recommendedMaxWorkingSetSize / (1024.0 * 1024.0 * 1024.0),
               dev.recommendedMaxWorkingSetSize / 1e9);
        printf("maxBufferLength:              %.2f GiB (%.2f GB)\n",
               dev.maxBufferLength / (1024.0 * 1024.0 * 1024.0),
               dev.maxBufferLength / 1e9);
        printf("Supports Apple7/8/9/Metal3:   %d / %d / %d / %d\n",
               [dev supportsFamily:MTLGPUFamilyApple7],
               [dev supportsFamily:MTLGPUFamilyApple8],
               [dev supportsFamily:MTLGPUFamilyApple9],
               [dev supportsFamily:MTLGPUFamilyMetal3]);
        printf("Target sustained window:      %.2f s per test\n\n", target_sec);
        fflush(stdout);

        // ====================================================================
        // PART 1: Peak simdgroup_matrix TFLOPS (FP16, BF16, FP32)
        // ====================================================================
        printf("--- PART 1: Sustained Peak simdgroup_matrix Compute (register-resident) ---\n");
        printf("%-18s | %10s | %10s | %10s | %7s | %10s\n",
               "Kernel", "Burst(TF)", "SustGPU(TF)", "SustWall(TF)", "Win(s)", "Checksum");
        printf("-------------------+------------+------------+------------+---------+-----------\n");

        const uint32_t num_tgs = 640;       // 64 TGs per core across 10 cores -> full occupancy
        const uint32_t simds_per_tg = 4;    // 128 threads/TG
        const uint32_t inner_iters = 512;   // 512 * 32 MMAs * 1024 FLOPs = 16.777M FLOPs/simdgroup
        // Per dispatch total FLOPs = 640 * 4 * 512 * 32 * 1024 = 42.950 GFLOPs (~12 ms @ 3.5 TF)
        const double flops_per_dispatch = double(num_tgs) * simds_per_tg * inner_iters * 32.0 * 1024.0;

        // Prepare alternating +/- small values for 8 * 512 = 4096 elements
        std::vector<float> init_f32(4096);
        std::vector<uint16_t> init_f16(4096), init_bf16(4096);
        for (size_t i = 0; i < init_f32.size(); ++i) {
            float sign = ((i + (i / 8)) & 1) ? 1.0f : -1.0f;
            float v = sign * (0.0625f + 0.001f * float(i & 7)) + 0.002f;
            init_f32[i] = v;
            init_f16[i] = float_to_fp16(v);
            init_bf16[i] = float_to_bf16(v);
        }

        id<MTLBuffer> buf_init_f16 = [dev newBufferWithBytes:init_f16.data() length:init_f16.size() * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_init_bf16 = [dev newBufferWithBytes:init_bf16.data() length:init_bf16.size() * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_init_f32 = [dev newBufferWithBytes:init_f32.data() length:init_f32.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_mma_out = [dev newBufferWithLength:num_tgs * simds_per_tg * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_iters = [dev newBufferWithBytes:&inner_iters length:sizeof(inner_iters) options:MTLResourceStorageModeShared];

        struct MmaTest { const char* name; id<MTLBuffer> init_buf; };
        MmaTest mma_tests[] = {
            {"peak_mma_fp16_fp16", buf_init_f16},
            {"peak_mma_fp16_fp32", buf_init_f16},
            {"peak_mma_bf16_fp32", buf_init_bf16},
            {"peak_mma_bf16_bf16", buf_init_bf16},
            {"peak_mma_fp32_fp32", buf_init_f32},
        };

        for (const auto& t : mma_tests) {
            id<MTLComputePipelineState> pso = make_pipeline(dev, lib, t.name);
            if (!pso) {
                printf("%-18s | UNSUPPORTED\n", t.name);
                continue;
            }
            const int dpcb = 8; // ~80-100ms per CB
            TimingResult tr = run_sustained(queue, dpcb, target_sec, ^(id<MTLComputeCommandEncoder> enc) {
                [enc setComputePipelineState:pso];
                [enc setBuffer:t.init_buf offset:0 atIndex:0];
                [enc setBuffer:buf_mma_out offset:0 atIndex:1];
                [enc setBuffer:buf_iters offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(num_tgs, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(simds_per_tg * 32, 1, 1)];
            });

            float* out_ptr = static_cast<float*>(buf_mma_out.contents);
            double chk = 0.0;
            for (uint32_t i = 0; i < num_tgs * simds_per_tg; ++i) chk += out_ptr[i];

            double burst_tf = (flops_per_dispatch * dpcb) / tr.first_gpu_s / 1e12;
            double sust_gpu_tf = (flops_per_dispatch * dpcb * tr.batches) / tr.sustained_gpu_s / 1e12;
            double sust_wall_tf = (flops_per_dispatch * dpcb * tr.batches) / tr.sustained_wall_s / 1e12;
            printf("%-18s | %10.3f | %10.3f | %10.3f | %7.2f | %10.2f\n",
                   t.name, burst_tf, sust_gpu_tf, sust_wall_tf, tr.sustained_wall_s, chk);
            fflush(stdout);
        }

        // ====================================================================
        // PART 2: Real Tiled GEMM at Exact LFM3 MLP Shape (2048 x 7680 x 2048)
        // ====================================================================
        printf("\n--- PART 2: Real Tiled GEMM at LFM3 MLP Shape (M=2048, N=7680, K=2048) ---\n");
        printf("%-18s | %10s | %10s | %10s | %7s | %12s\n",
               "Kernel", "Burst(TF)", "SustGPU(TF)", "SustWall(TF)", "Win(s)", "MaxErr(16pt)");
        printf("-------------------+------------+------------+------------+---------+-------------\n");

        const GemmParams gp = {2048, 7680, 2048};
        const double gemm_flops = 2.0 * gp.M * gp.N * gp.K; // 64.425 GFLOPs
        std::mt19937 rng(42);
        std::uniform_real_distribution<float> dist(-0.25f, 0.25f);

        std::vector<float> A_f32(size_t(gp.M) * gp.K), B_f32(size_t(gp.K) * gp.N);
        std::vector<uint16_t> A_f16(A_f32.size()), B_f16(B_f32.size());
        std::vector<uint16_t> A_bf16(A_f32.size()), B_bf16(B_f32.size());
        for (size_t i = 0; i < A_f32.size(); ++i) {
            float v = dist(rng);
            A_f32[i] = v;
            A_f16[i] = float_to_fp16(v);
            A_bf16[i] = float_to_bf16(v);
        }
        for (size_t i = 0; i < B_f32.size(); ++i) {
            float v = dist(rng);
            B_f32[i] = v;
            B_f16[i] = float_to_fp16(v);
            B_bf16[i] = float_to_bf16(v);
        }

        id<MTLBuffer> buf_C = [dev newBufferWithLength:size_t(gp.M) * gp.N * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_gp = [dev newBufferWithBytes:&gp length:sizeof(gp) options:MTLResourceStorageModeShared];

        auto run_gemm_test = [&](const char* name, const void* a_ptr, size_t a_bytes,
                                 const void* b_ptr, size_t b_bytes, int dtype_id) {
            id<MTLComputePipelineState> pso = make_pipeline(dev, lib, name);
            if (!pso) return;
            id<MTLBuffer> buf_A = [dev newBufferWithBytes:a_ptr length:a_bytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> buf_B = [dev newBufferWithBytes:b_ptr length:b_bytes options:MTLResourceStorageModeShared];

            const int dpcb = 4;
            TimingResult tr = run_sustained(queue, dpcb, target_sec, ^(id<MTLComputeCommandEncoder> enc) {
                [enc setComputePipelineState:pso];
                [enc setBuffer:buf_A offset:0 atIndex:0];
                [enc setBuffer:buf_B offset:0 atIndex:1];
                [enc setBuffer:buf_C offset:0 atIndex:2];
                [enc setBuffer:buf_gp offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(gp.N / 64, gp.M / 64, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            });

            // Spot-check 16 deterministic points on CPU
            float* C_out = static_cast<float*>(buf_C.contents);
            float max_err = 0.0f;
            for (int s = 0; s < 16; ++s) {
                uint32_t r = (s * 131u + 7u) % gp.M;
                uint32_t c = (s * 499u + 13u) % gp.N;
                double ref = 0.0;
                for (uint32_t k = 0; k < gp.K; ++k) {
                    float av = (dtype_id == 0) ? fp16_to_float(A_f16[r * gp.K + k])
                             : (dtype_id == 1) ? bf16_to_float(A_bf16[r * gp.K + k])
                                               : A_f32[r * gp.K + k];
                    float bv = (dtype_id == 0) ? fp16_to_float(B_f16[k * gp.N + c])
                             : (dtype_id == 1) ? bf16_to_float(B_bf16[k * gp.N + c])
                                               : B_f32[k * gp.N + c];
                    ref += double(av) * double(bv);
                }
                float err_v = std::fabs(C_out[r * gp.N + c] - float(ref));
                if (err_v > max_err) max_err = err_v;
            }

            double burst_tf = (gemm_flops * dpcb) / tr.first_gpu_s / 1e12;
            double sust_gpu_tf = (gemm_flops * dpcb * tr.batches) / tr.sustained_gpu_s / 1e12;
            double sust_wall_tf = (gemm_flops * dpcb * tr.batches) / tr.sustained_wall_s / 1e12;
            printf("%-18s | %10.3f | %10.3f | %10.3f | %7.2f | %9.2e %s\n",
                   name, burst_tf, sust_gpu_tf, sust_wall_tf, tr.sustained_wall_s,
                   max_err, (max_err < 1e-2f ? "OK" : "FAIL"));
            fflush(stdout);
        };

        run_gemm_test("gemm_fp16_fp32", A_f16.data(), A_f16.size() * 2, B_f16.data(), B_f16.size() * 2, 0);
        run_gemm_test("gemm_bf16_fp32", A_bf16.data(), A_bf16.size() * 2, B_bf16.data(), B_bf16.size() * 2, 1);
        run_gemm_test("gemm_fp32_fp32", A_f32.data(), A_f32.size() * 4, B_f32.data(), B_f32.size() * 4, 2);

        // Release GEMM buffers before allocating 512 MB bandwidth buffers
        A_f32.clear(); A_f32.shrink_to_fit();
        B_f32.clear(); B_f32.shrink_to_fit();
        A_f16.clear(); A_f16.shrink_to_fit();
        B_f16.clear(); B_f16.shrink_to_fit();
        A_bf16.clear(); A_bf16.shrink_to_fit();
        B_bf16.clear(); B_bf16.shrink_to_fit();
        buf_C = nil;

        // ====================================================================
        // PART 3: Uncacheable Memory Bandwidth (512 MB >> 16 MB M3 SLC)
        // ====================================================================
        printf("\n--- PART 3: Uncacheable Memory Bandwidth (512 MB backing buffer) ---\n");
        printf("%-18s | %10s | %10s | %10s | %7s | %10s\n",
               "Kernel", "Burst(GB/s)", "SustGPU", "SustWall", "Win(s)", "Checksum");
        printf("-------------------+------------+------------+------------+---------+-----------\n");

        const size_t bw_bytes = 512ull * 1024ull * 1024ull; // 512 MiB = 536.87 MB
        const uint32_t n_vec4 = static_cast<uint32_t>(bw_bytes / 16ull);
        id<MTLBuffer> buf_src = [dev newBufferWithLength:bw_bytes options:MTLResourceStorageModeShared];
        // Touch every page with non-zero data so pages are physically backed & not zero-compressed
        {
            uint32_t* p = static_cast<uint32_t*>(buf_src.contents);
            size_t n_u32 = bw_bytes / 4;
            for (size_t i = 0; i < n_u32; i += 4) {
                float v = 1.0f + float((i >> 2) & 15) * 0.01f;
                uint32_t u;
                memcpy(&u, &v, 4);
                p[i] = u; p[i+1] = u; p[i+2] = u; p[i+3] = u;
            }
        }

        // 3a. Pure streaming read (512 MiB)
        {
            id<MTLComputePipelineState> pso = make_pipeline(dev, lib, "bw_read_float4");
            const uint32_t read_tgs = 4096;
            const uint32_t read_tpb = 256;
            id<MTLBuffer> buf_sink = [dev newBufferWithLength:read_tgs * 16 options:MTLResourceStorageModeShared];
            id<MTLBuffer> buf_n = [dev newBufferWithBytes:&n_vec4 length:sizeof(n_vec4) options:MTLResourceStorageModeShared];
            const int dpcb = 16; // 8 GiB per CB (~90 ms)
            TimingResult tr = run_sustained(queue, dpcb, target_sec, ^(id<MTLComputeCommandEncoder> enc) {
                [enc setComputePipelineState:pso];
                [enc setBuffer:buf_src offset:0 atIndex:0];
                [enc setBuffer:buf_sink offset:0 atIndex:1];
                [enc setBuffer:buf_n offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(read_tgs, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(read_tpb, 1, 1)];
            });
            float* sp = static_cast<float*>(buf_sink.contents);
            double chk = 0.0;
            for (uint32_t i = 0; i < read_tgs; ++i) chk += sp[i * 4];
            double burst_gb = (double(bw_bytes) * dpcb) / tr.first_gpu_s / 1e9;
            double sust_gpu_gb = (double(bw_bytes) * dpcb * tr.batches) / tr.sustained_gpu_s / 1e9;
            double sust_wall_gb = (double(bw_bytes) * dpcb * tr.batches) / tr.sustained_wall_s / 1e9;
            printf("%-18s | %10.2f | %10.2f | %10.2f | %7.2f | %10.2e\n",
                   "bw_read_512MiB", burst_gb, sust_gpu_gb, sust_wall_gb, tr.sustained_wall_s, chk);
            fflush(stdout);
        }

        // 3b. Streaming read+write copy (256 MiB -> 256 MiB = 512 MiB traffic)
        {
            id<MTLComputePipelineState> pso = make_pipeline(dev, lib, "bw_copy_float4");
            const size_t half_bytes = bw_bytes / 2;
            const uint32_t n_half_vec4 = static_cast<uint32_t>(half_bytes / 16ull);
            id<MTLBuffer> buf_dst = [dev newBufferWithLength:half_bytes options:MTLResourceStorageModeShared];
            memset(buf_dst.contents, 1, half_bytes); // fault in destination pages
            id<MTLBuffer> buf_n = [dev newBufferWithBytes:&n_half_vec4 length:sizeof(n_half_vec4) options:MTLResourceStorageModeShared];
            const uint32_t copy_tgs = 4096;
            const uint32_t copy_tpb = 256;
            const int dpcb = 16;
            TimingResult tr = run_sustained(queue, dpcb, target_sec, ^(id<MTLComputeCommandEncoder> enc) {
                [enc setComputePipelineState:pso];
                [enc setBuffer:buf_src offset:0 atIndex:0];
                [enc setBuffer:buf_dst offset:0 atIndex:1];
                [enc setBuffer:buf_n offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(copy_tgs, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(copy_tpb, 1, 1)];
            });
            float* dp = static_cast<float*>(buf_dst.contents);
            double chk = dp[0] + dp[n_half_vec4 * 4 - 1];
            double total_bytes = double(half_bytes) * 2.0; // 256 MiB read + 256 MiB write
            double burst_gb = (total_bytes * dpcb) / tr.first_gpu_s / 1e9;
            double sust_gpu_gb = (total_bytes * dpcb * tr.batches) / tr.sustained_gpu_s / 1e9;
            double sust_wall_gb = (total_bytes * dpcb * tr.batches) / tr.sustained_wall_s / 1e9;
            printf("%-18s | %10.2f | %10.2f | %10.2f | %7.2f | %10.2f\n",
                   "bw_copy_256MiBx2", burst_gb, sust_gpu_gb, sust_wall_gb, tr.sustained_wall_s, chk);
            fflush(stdout);
        }

        // 3c. Random-order 4 KiB page read over 512 MiB pool (131,072 pages shuffled)
        {
            id<MTLComputePipelineState> pso = make_pipeline(dev, lib, "bw_paged_read_4k");
            const uint32_t total_pages = static_cast<uint32_t>(bw_bytes / 4096ull); // 131,072 pages
            std::vector<uint32_t> pids(total_pages);
            std::iota(pids.begin(), pids.end(), 0u);
            std::shuffle(pids.begin(), pids.end(), rng);
            const uint32_t pages_per_tg = 32;
            const uint32_t paged_tgs = total_pages / pages_per_tg; // 4096 TGs
            id<MTLBuffer> buf_pids = [dev newBufferWithBytes:pids.data() length:pids.size() * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> buf_sink = [dev newBufferWithLength:paged_tgs * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> buf_ppt = [dev newBufferWithBytes:&pages_per_tg length:sizeof(pages_per_tg) options:MTLResourceStorageModeShared];
            const int dpcb = 16;
            TimingResult tr = run_sustained(queue, dpcb, target_sec, ^(id<MTLComputeCommandEncoder> enc) {
                [enc setComputePipelineState:pso];
                [enc setBuffer:buf_src offset:0 atIndex:0];
                [enc setBuffer:buf_pids offset:0 atIndex:1];
                [enc setBuffer:buf_sink offset:0 atIndex:2];
                [enc setBuffer:buf_ppt offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(paged_tgs, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            });
            float* sp = static_cast<float*>(buf_sink.contents);
            double chk = 0.0;
            for (uint32_t i = 0; i < paged_tgs; ++i) chk += sp[i];
            double burst_gb = (double(bw_bytes) * dpcb) / tr.first_gpu_s / 1e9;
            double sust_gpu_gb = (double(bw_bytes) * dpcb * tr.batches) / tr.sustained_gpu_s / 1e9;
            double sust_wall_gb = (double(bw_bytes) * dpcb * tr.batches) / tr.sustained_wall_s / 1e9;
            printf("%-18s | %10.2f | %10.2f | %10.2f | %7.2f | %10.2e\n",
                   "bw_paged_4KiB_rnd", burst_gb, sust_gpu_gb, sust_wall_gb, tr.sustained_wall_s, chk);
            fflush(stdout);
        }

        printf("\nNote: GB/s uses decimal 1e9 bytes/s (matching Apple's 100 GB/s spec; divide by 1.0737 for GiB/s).\n");
        return 0;
    }
}
