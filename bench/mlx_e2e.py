"""End-to-end MLX baseline: read a prompt in chunks, then write tokens. Random token ids, greedy."""
import argparse, json, pathlib, subprocess, time
import mlx.core as mx
from mlx_vlm.utils import load_model

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--n", type=int, nargs="+", default=[8192])
ap.add_argument("--chunk", type=int, nargs="+", default=[2048])
ap.add_argument("--gen", type=int, default=64)
ap.add_argument("--limit", type=float, default=780, help="stop a run after this many seconds")
a = ap.parse_args()
lm = load_model(pathlib.Path(a.model)).language_model
mx.eval(lm.parameters()); mx.random.seed(0)
swap = lambda: subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout.split()[5]

def step(x, cache):
    h = lm.model(x, cache)[:, -1]
    return mx.argmax(lm.model.embed_tokens.as_linear(h), -1)

# warm up kernels
c = lm.make_cache(); mx.eval(step(mx.random.randint(0, 120000, (1, 512)), c)); del c
for n in a.n:
    for ch in a.chunk:
        ids = mx.random.randint(0, 120000, (1, n)); mx.eval(ids)
        cache = lm.make_cache(); mx.reset_peak_memory(); t0 = time.perf_counter(); done = 0
        while done < n:
            y = step(ids[:, done:done + ch], cache); mx.eval(y, [k.state for k in cache]); done += min(ch, n - done)
            if time.perf_counter() - t0 > a.limit: break
        tp = time.perf_counter() - t0; t1 = time.perf_counter()
        for _ in range(a.gen):
            y = step(y[:, None], cache); mx.eval(y)
        tg = time.perf_counter() - t1
        print(json.dumps(dict(n=done, chunk=ch, prompt_s=round(tp, 2), prompt_tps=round(done / tp, 1),
              gen_tps=round(a.gen / tg, 2), peak_gb=round(mx.get_peak_memory() / 1e9, 2), swap_used=swap())), flush=True)
