"""Attention block in the Neural Engine's own layout: channels first, one model input per KV head batch."""
import time, warnings, numpy as np, coremltools as ct, pathlib
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
warnings.filterwarnings("ignore"); rng = np.random.default_rng(0)
def build(G, N, heads, soft):
    spec = lambda *s: mb.TensorSpec(s, types.fp16)
    @mb.program(input_specs=[spec(heads, 128, 1, G), spec(heads, 128, 1, N), spec(heads, 128, 1, N)], opset_version=ct.target.macOS15)
    def prog(q, k, v):
        sq = lambda t: mb.transpose(x=t, perm=[0, 2, 3, 1])                      # heads,1,len,128
        s = mb.matmul(x=mb.mul(x=sq(q), y=np.float16(128 ** -.5)), y=k if False else mb.transpose(x=k, perm=[0, 2, 1, 3]))
        if soft: s = mb.softmax(x=s, axis=-1)
        return mb.matmul(x=s, y=sq(v), name="o")
    return ct.convert(prog, minimum_deployment_target=ct.target.macOS15, compute_units=ct.ComputeUnit.CPU_AND_NE)
for G, N, h, soft in ((512, 512, 4, True), (1024, 1024, 4, True), (1024, 1024, 4, False), (2048, 1024, 1, True)):
    p = f"models/ane/attn2_{G}_{N}_{h}_{int(soft)}.mlpackage"
    if not pathlib.Path(p).exists(): build(G, N, h, soft).save(p)
    x = {a: (rng.standard_normal((h, 128, 1, n)) * .25).astype(np.float16) for a, n in (("q", G), ("k", N), ("v", N))}; r = []
    for u in ("CPU_AND_NE", "CPU_ONLY"):
        m = ct.models.MLModel(p, compute_units=getattr(ct.ComputeUnit, u)); m.predict(x); n = 0; t = time.perf_counter()
        while time.perf_counter() - t < 1: m.predict(x); n += 1
        s = (time.perf_counter() - t) / n; r.append(f"{u} {1e3*s:.1f} ms {h*G*N*512/s/1e12:.2f} TFLOPS")
    print(f"{h} KV heads, {G} rows x {N} keys, softmax {soft}:", " | ".join(r), flush=True)
