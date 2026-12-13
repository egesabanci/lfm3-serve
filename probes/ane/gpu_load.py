"""Keep the GPU busy with LFM3-shaped attention and print its speed every second."""
import sys, time, mlx.core as mx
N, M, secs = 65536, 2048, float(sys.argv[1])
q = (mx.random.normal((1, 16, M, 128)) * .25).astype(mx.float16); k, v = ((mx.random.normal((1, 4, N, 128)) * .25).astype(mx.float16) for _ in range(2))
mx.eval(q, k, v); f = lambda: mx.fast.scaled_dot_product_attention(q, k, v, scale=128 ** -.5, mask="causal"); mx.eval(f())
fl = 16 * 512 * (M * (N - M) + M * (M + 1) / 2); t0 = time.time()
while time.time() - t0 < secs:
    t = time.perf_counter(); n = 0
    while time.perf_counter() - t < 1: mx.eval(f()); n += 1
    print(f"{time.time():.1f} GPU {fl*n/(time.perf_counter()-t)/1e12:.2f} TFLOPS", flush=True)
