"""Run the real segment (layers 3, 4, 5) on the Neural Engine: right answer, and how fast?"""
import sys, pathlib, time, warnings, numpy as np, coremltools as ct
warnings.filterwarnings("ignore"); sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
from engine.ne.segment import build, UP_CONV
npz, T, which = sys.argv[1], 2048, [int(i) for i in sys.argv[2].split(",")]
d = np.load(npz); kinds = {3: "conv", 4: "sliding", 5: "conv"}; src = {3: "x_in", 4: "x4", 5: "x5"}; dst = {3: "x4", 4: "x5", 5: "x_out"}
layers = [(i, kinds[i], {k.split(".")[1]: d[k] for k in d.files if k.startswith(f"{i}.")}) for i in which]
p = pathlib.Path(f"models/ane/seg_{'_'.join(map(str, which))}.mlpackage")
if "--rebuild" in sys.argv or not p.exists(): build(layers, T).save(str(p))
t = time.perf_counter(); m = ct.models.MLModel(str(p), compute_units=ct.ComputeUnit.CPU_AND_NE); load = time.perf_counter() - t
feed = {"x": d[src[which[0]]].T[None, :, None]}
for i in which:
    if kinds[i] == "conv": feed[f"c{i}"] = (d[f"conv_state{i}"].T[None, :, None] * np.float16(UP_CONV)); continue
    k = d["k_state"].astype(np.float32); pos = np.arange(T - 256, T)[:, None] * (1e4 ** (-np.arange(64) / 64)); c, s = np.cos(pos), np.sin(pos)
    a, b = k[..., :64], k[..., 64:]; k = np.concatenate([a * c + b * s, b * c - a * s], -1)      # undo the rotation
    feed[f"k{i}"] = k.transpose(0, 2, 1)[:, :, None].astype(np.float16); feed[f"v{i}"] = d["v_state"].transpose(0, 2, 1)[:, :, None]
t = time.perf_counter(); r = m.predict(feed); first = time.perf_counter() - t
y = r["y"][0, :, 0].T.astype(np.float32); want = d[dst[which[-1]]].astype(np.float32); e = np.linalg.norm(y - want, axis=1) / np.linalg.norm(want, axis=1)
n, t = 0, time.perf_counter()
while time.perf_counter() - t < 1.5: m.predict(feed); n += 1
ms = 1e3 * (time.perf_counter() - t) / n
print(f"layers {which}: error mean {e.mean():.2e} worst token {e.max():.2e} | {ms:.1f} ms | load {load:.1f} s, first run {first:.2f} s", flush=True)
np.save("models/ane/seg/ne_out_%s.npy" % "_".join(map(str, which)), y)
