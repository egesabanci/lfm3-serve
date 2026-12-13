"""Ask LFM3-1.7B something, with a document of up to 262,144 tokens in total.

  .venv-mlx/bin/python run.py "What is this about?" --file report.txt
"""
import argparse, logging, os, pathlib, sys, time, warnings
import mlx.core as mx
os.environ |= {"TRANSFORMERS_VERBOSITY": "error", "TRANSFORMERS_NO_ADVISORY_WARNINGS": "1", "TOKENIZERS_PARALLELISM": "false", "TQDM_DISABLE": "1"}; logging.disable(logging.WARNING); warnings.filterwarnings("ignore")
ROOT = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(ROOT))
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("question"); ap.add_argument("--file", nargs="*", default=[], help="text files to read first")
ap.add_argument("--max-new", type=int, default=512); ap.add_argument("--gpu-only", action="store_true", help="don't use the Neural Engine")
ap.add_argument("--no-guess", action="store_true", help="write one token at a time"); a = ap.parse_args()
files = [pathlib.Path(f).resolve() for f in a.file]; os.chdir(ROOT)

from transformers import AutoTokenizer
from engine.runtime import generate_greedy, patch_model
from engine.weights import load
tok = AutoTokenizer.from_pretrained("models/LFM3-1.7B"); text = "\n\n".join(f.read_text(errors="ignore") for f in files)
ids = tok.apply_chat_template([{"role": "user", "content": f"{text}\n\n{a.question}" if text else a.question}], add_generation_prompt=True, tokenize=True, return_dict=False)
if len(ids) + a.max_new > 262144: sys.exit(f"Too long: {len(ids):,} tokens of prompt plus {a.max_new:,} to write. The limit is 262,144.")
mx.set_cache_limit(1 << 30); lm = patch_model(load()); reader = None
if len(ids) >= 4096 and not a.gpu_only:
    from engine.ne.split import SplitReader
    reader = SplitReader(lm).read                                      # the first start builds the segments, about 2 minutes
shown, out = "", []
def show(new):
    global shown
    out.extend(new); s = tok.decode(out, skip_special_tokens=True)
    if not s.endswith("�"): print(s[len(shown):], end="", flush=True); shown = s
print(f"Reading {len(ids):,} tokens ...", file=sys.stderr, flush=True)
r = generate_greedy(lm, ids, max_new_tokens=a.max_new, speculative=not a.no_guess, reader=reader, on_tokens=show)
print(f"\n\nRead {len(ids):,} tokens in {r.prefill_sec:.1f} s ({len(ids) / r.prefill_sec:.0f} tok/s), wrote {r.total_generated} at {r.tok_per_sec:.1f} tok/s.", file=sys.stderr)
