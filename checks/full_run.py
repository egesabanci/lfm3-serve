"""One real long prompt with 4 planted facts: speed, heat, memory, and are the facts found?

  python checks/full_run.py <total tokens> <out.json> <text files ...>
Stops early on numbers that aren't finite, more than 1 GB of extra swap, or 14.5 minutes.
"""
import json, pathlib, re, subprocess, sys, time
import mlx.core as mx
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from transformers import AutoTokenizer
from engine.ne.split import SplitReader
from engine.runtime import generate_greedy, patch_model
from engine.weights import load
total, out, files, NEW, LIMIT = int(sys.argv[1]), sys.argv[2], sys.argv[3:], 512, 14.5 * 60
swap = lambda: float(re.search(r"used = ([\d.]+)M", subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout)[1])
tok = AutoTokenizer.from_pretrained("models/LFM3-1.7B"); enc = lambda s: tok.encode(s, add_special_tokens=False)
facts = [(.10, "the harbor gate code", "MARE-6192"), (.35, "the greenhouse humidity limit in percent", "73"), (.65, "the name of the backup server", "kestrel-904"), (.90, "the library's lost-and-found shelf number", "4805")]
q = "\n\nThe text above hides four notes that start with 'Note to self'. Using them, answer each with only the value, one per line:\n" + "\n".join(f"{i}. What is {n}?" for i, (_, n, _) in enumerate(facts, 1))
marker = "@@BODY@@"; a, b = tok.apply_chat_template([{"role": "user", "content": marker + q}], add_generation_prompt=True, tokenize=False).split(marker)
a, b = enc(a), enc(b); notes = [(d, enc(f"\n\nNote to self: {n} is {v}.\n\n")) for d, n, v in facts]
room = total - NEW - len(a) - len(b) - sum(len(t) for _, t in notes)
body = enc("\n\n".join(pathlib.Path(f).read_text(errors="ignore") for f in files)); assert len(body) >= room, f"only {len(body)} tokens of text, {room} needed"
ids, last = list(a), 0
for d, t in notes: cut = int(d * room); ids += body[last:cut] + t; last = cut
ids += body[last:room] + b; assert len(ids) == total - NEW, (len(ids), total - NEW)

mx.set_cache_limit(1 << 30); lm = patch_model(load()); sr = SplitReader(lm); s0, t0, log = swap(), time.perf_counter(), []
def watch(n, h):
    t = time.perf_counter() - t0; bad = not bool(mx.isfinite(h).all()); s = swap() - s0; log.append((n, round(t, 2), round(s)))
    if len(log) % 16 == 0 or n == len(ids): print(f"{n:>7,} tokens  {t:6.1f} s  last chunk {t - (log[-2][1] if len(log) > 1 else 0):5.2f} s  extra swap {s:.0f} MB", flush=True)
    if bad or s > 1024 or t > LIMIT: json.dump({"stopped": True, "bad_numbers": bad, "log": log}, open(out, "w")); sys.exit(f"STOPPED at {n:,} tokens: bad numbers {bad}, extra swap {s:.0f} MB, {t:.0f} s")
r = generate_greedy(lm, ids, max_new_tokens=NEW, speculative=True, reader=lambda i, c: sr.read(i, c, watch)); text = tok.decode(r.tokens)
answer = text.split("</think>", 1)[1] if "</think>" in text else ""; found = {n: {"in answer": v in answer, "anywhere": v in text} for _, n, v in facts}
res = {"prompt_tokens": len(ids), "read_s": r.prefill_sec, "read_tps": len(ids) / r.prefill_sec, "written": r.total_generated, "write_tps": r.tok_per_sec, "checks": r.verify_steps, "singles": r.single_steps, "guessed": r.total_drafted, "guesses_right": r.total_accepted_drafts,
       "found": found, "peak_gpu_gb": mx.get_peak_memory() / 1e9, "extra_swap_mb": swap() - s0, "ms": sr.ms, "log": log, "text": text}
json.dump(res, open(out, "w"), indent=1)
print(f"read {len(ids):,} tokens in {r.prefill_sec:.1f} s = {res['read_tps']:.0f} tok/s | wrote {r.total_generated} at {r.tok_per_sec:.1f} tok/s ({r.verify_steps} checks, {r.single_steps} singles, {r.total_accepted_drafts}/{r.total_drafted} guesses right) | peak GPU {res['peak_gpu_gb']:.2f} GB, extra swap {res['extra_swap_mb']:.0f} MB")
print("found:", found); print("heat:", subprocess.run(["pmset", "-g", "therm"], capture_output=True, text=True).stdout.replace("\n", " ")[:200]); print("text:", repr(text[-700:]))
