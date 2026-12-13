"""Can the Neural Engine run blocks of LFM3's global attention? 16 query heads, 4 KV heads, 128 dims."""
import pathlib, time, warnings, sys
import numpy as np, coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
warnings.filterwarnings("ignore"); rng = np.random.default_rng(0)

def build(M, N):
    """One far block (no causal edge): returns its output and log-sum-exp, so blocks can be merged exactly later."""
    G = 4 * M                                             # 4 query heads stacked as rows of one KV head
    spec = lambda *s: mb.TensorSpec(s, types.fp16)
    @mb.program(input_specs=[spec(1, 4, G, 128), spec(1, 4, N, 128), spec(1, 4, N, 128)], opset_version=ct.target.macOS15)
    def prog(q, k, v):
        s = mb.matmul(x=mb.mul(x=q, y=np.float16(128 ** -.5)), y=k, transpose_y=True)
        m = mb.reduce_max(x=s, axes=[-1], keep_dims=True)
        l = mb.reduce_sum(x=mb.exp(x=mb.sub(x=s, y=m)), axes=[-1], keep_dims=True)
        return mb.matmul(x=mb.softmax(x=s, axis=-1), y=v, name="o"), mb.identity(x=m, name="m"), mb.identity(x=l, name="l")
    return ct.convert(prog, minimum_deployment_target=ct.target.macOS15, compute_units=ct.ComputeUnit.CPU_AND_NE)

for M, N in ((128, 512), (256, 1024), (512, 1024), (512, 2048), (1024, 1024)):
    p = pathlib.Path(f"models/ane/attn_{M}_{N}.mlpackage")
    if not p.exists(): build(M, N).save(str(p))
    x = {"q": rng.standard_normal((1, 4, 4 * M, 128)) * .25, "k": rng.standard_normal((1, 4, N, 128)) * .25, "v": rng.standard_normal((1, 4, N, 128)) * .25}
    x = {a: b.astype(np.float16) for a, b in x.items()}; r = []
    for u in ("CPU_AND_NE", "CPU_ONLY"):
        m = ct.models.MLModel(str(p), compute_units=getattr(ct.ComputeUnit, u)); m.predict(x); n = 0; t = time.perf_counter()
        while time.perf_counter() - t < 1: y = m.predict(x); n += 1
        s = (time.perf_counter() - t) / n; r.append(f"{u} {1e3*s:.1f} ms {16*M*N*512/s/1e12:.2f} TFLOPS")
    print(f"{M} queries x {N} keys:", " | ".join(r), flush=True)
