"""Where does the Neural Engine's error in a conv layer come from? Checks each step against float32."""
import sys, pathlib, warnings, numpy as np, coremltools as ct
warnings.filterwarnings("ignore"); sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
from engine.ne import segment as S
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
d = np.load(sys.argv[1]); T = 2048; f = np.float32; i = 3; p = {k.split(".")[1]: d[k] for k in d.files if k.startswith("3.")}
P = {k: v.astype(f) for k, v in p.items()}; x = d["x_in"].T.astype(f); st = d["conv_state3"].T.astype(f)
R = lambda a, w: a / np.sqrt((a * a).mean(0, keepdims=True) + 1e-5) * w[:, None]
ref = {}; ref["norm1"] = R(x, P["n1"]); ref["in_proj"] = P["in"] @ ref["norm1"]; b, c, v = np.split(ref["in_proj"], 3); g = np.concatenate([st, b * v], 1)
ref["conv"] = sum(P["c"][:, j:j + 1] * g[:, j:j + T] for j in range(7)); ref["out_proj"] = P["out"] @ (c * ref["conv"]); ref["h"] = x + R(ref["out_proj"], P["n2"])
ref["norm3"] = R(ref["h"], P["n3"]); ref["w1"] = P["w1"] @ ref["norm3"]; ref["w3"] = P["w3"] @ ref["norm3"]; ref["product"] = ref["w1"] / (1 + np.exp(-ref["w1"])) * ref["w3"]
ref["w2"] = P["w2"] @ ref["product"]; ref["y"] = ref["h"] + R(ref["w2"], P["n4"])
# each step gets the exact input, so errors do not add up
sp = lambda n: mb.TensorSpec((1, n, 1, T), types.fp16)
F16 = lambda a: a.astype(np.float16)[None, :, None]
sig = lambda t: mb.mul(x=t, y=mb.sigmoid(x=t))
def expo(t):                                                           # silu from exp on the negative side only
    e = mb.exp(x=mb.mul(x=mb.abs(x=t), y=np.float16(-1))); return mb.mul(x=t, y=mb.select(cond=mb.greater(x=t, y=np.float16(0)), a=mb.real_div(x=np.float16(1), y=mb.add(x=e, y=np.float16(1))), b=mb.real_div(x=e, y=mb.add(x=e, y=np.float16(1)))))
ref["silu"] = ref["w1"] / (1 + np.exp(-ref["w1"])); ref["depthwise x32"] = 32 * ref["conv"]; ref["out_proj x32"] = 32 * ref["out_proj"]; ref["w2 x4"] = 4 * ref["w2"]
for k in ("silu sigmoid", "silu exp", "silu hard"): ref[k] = ref["silu"]
ref["silu*w3"] = ref["product"]
dw = lambda t: mb.conv(x=mb.pad(x=t, pad=[0, 0, 0, 0, 0, 0, 6, 0], mode="constant", constant_val=np.float16(0)), weight=p["c"][:, None, None, :], groups=2048, pad_type="valid")
gg = g[:, 6:].copy(); g0 = np.concatenate([np.zeros_like(st), gg], 1); ref["depthwise x32"] = 32 * sum(P["c"][:, j:j + 1] * g0[:, j:j + T] for j in range(7))
tests = {"depthwise x32": (32 * gg, dw), "out_proj x32": (32 * c * ref["conv"], lambda t: S.lin(t, p["out"])), "w2 x4": (4 * ref["product"], lambda t: S.lin(t, p["w2"])),
         "silu": (ref["w1"], lambda t: mb.silu(x=t)), "silu sigmoid": (ref["w1"], sig), "silu exp": (ref["w1"], expo)}
for n, (inp, fn) in tests.items():
    prog = mb.program(input_specs=[sp(inp.shape[0])], opset_version=ct.target.macOS15)(lambda t: mb.identity(x=fn(t), name="o"))
    m = ct.convert(prog, minimum_deployment_target=ct.target.macOS15); m.save("models/ane/seg/tmp.mlpackage"); r = []
    for u in ("CPU_AND_NE", "CPU_ONLY"):
        o = list(ct.models.MLModel("models/ane/seg/tmp.mlpackage", compute_units=getattr(ct.ComputeUnit, u)).predict({"t": F16(inp)}).values())[0][0, :, 0].astype(f)
        r.append(f"{u} {np.linalg.norm(o - ref[n]) / np.linalg.norm(ref[n]):.2e}")
    print(n, " ".join(r), "| biggest input %.3g output %.3g" % (np.abs(inp).max(), np.abs(ref[n]).max()), flush=True)
print("reference itself against MLX: %.2e" % (np.linalg.norm(ref["y"].T - d["x4"].astype(f)) / np.linalg.norm(d["x4"].astype(f))))
