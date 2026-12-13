"""How fast can the Neural Engine run LFM3's MLP on a chunk of tokens? Random weights, speed only."""
import argparse, pathlib, time, warnings
import numpy as np, coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--tokens", type=int, nargs="+", default=[512, 2048]); ap.add_argument("--layers", type=int, default=2)
ap.add_argument("--seconds", type=float, default=2); ap.add_argument("--dir", default="models/ane"); ap.add_argument("--rows", type=int, default=32, help="1 = one long row"); a = ap.parse_args()
D, H = 2048, 7680; rng = np.random.default_rng(0); W = lambda o, i: (rng.standard_normal((o, i, 1, 1)) * 0.02).astype(np.float16)

def build(T, shape):
    @mb.program(input_specs=[mb.TensorSpec((1, D, *shape), types.fp16)], opset_version=ct.target.macOS15)
    def prog(x):
        for _ in range(a.layers):
            g = mb.silu(x=mb.conv(x=x, weight=W(H, D))); u = mb.conv(x=x, weight=W(H, D))
            x = mb.add(x=x, y=mb.conv(x=mb.mul(x=g, y=u), weight=W(D, H)))
        return x
    return ct.convert(prog, minimum_deployment_target=ct.target.macOS15, compute_units=ct.ComputeUnit.CPU_AND_NE)

for T in a.tokens:
    shape = (a.rows, T // a.rows)
    p = pathlib.Path(a.dir) / (f"mlp_{T}_{a.layers}" + ("" if a.rows == 32 else f"_r{a.rows}") + ".mlpackage")
    if not p.exists(): p.parent.mkdir(parents=True, exist_ok=True); build(T, shape).save(str(p))
    for units in ("CPU_AND_NE", "CPU_ONLY"):
        m = ct.models.MLModel(str(p), compute_units=getattr(ct.ComputeUnit, units)); k = list(m.input_description)[0]
        x = {k: rng.standard_normal((1, D, *shape)).astype(np.float16)}; m.predict(x); n = 0; t = time.perf_counter()
        while time.perf_counter() - t < a.seconds: m.predict(x); n += 1
        s = (time.perf_counter() - t) / n; fl = 2 * 3 * D * H * T * a.layers
        print(f"{T} tokens x {a.layers} MLPs, {a.rows} rows, {units}: {1e3*s:.1f} ms = {fl/s/1e12:.2f} TFLOPS", flush=True)
