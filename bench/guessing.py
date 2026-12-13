"""How much guessing helps: the same answers written with and without it, on free text and on a quote.

Run: .venv-mlx/bin/python bench/guessing.py some-text.txt
"""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from transformers import AutoTokenizer
from engine.session import Sampler, Session
from engine.weights import load

tok = AutoTokenizer.from_pretrained("models/LFM3-1.7B"); s = Session(load(), 24576); doc = pathlib.Path(sys.argv[1]).read_text()[:20000]
tests = {"warm up": "Hi", "free story": "Write a 150 word story about a lighthouse.", "quote from a text": doc + "\n\nRepeat the first two paragraphs of the text above word for word."}
for name, q in tests.items():
    ids = tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True, tokenize=True, return_dict=False, enable_thinking=False)
    for mode, sampler in (("greedy", lambda: Sampler(0, 0, 1)), ("temperature 0.1, penalty 1.1", lambda: Sampler(seed=1))):
        out = []
        for guess in (False, True):
            s.read(ids); list(s.write(250, sampler(), {tok.eos_token_id}, guess=guess)); w = s.write_stats
            out.append(f"{w['tokens'] / max(w['seconds'], 1e-9):.0f} tokens/s" + (f" ({w['right']} of {w['guessed']} guesses right)" if guess else ""))
        if name != "warm up": print(f"{name} ({len(ids):,} tokens read), {mode}: {out[0]} without guessing, {out[1]} with", flush=True)
