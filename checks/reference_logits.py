"""Ground-truth logits from Liquid's own modeling code.

Writes tokens.i32 and ref_fp32.f32 (POSITIONS x vocab), then compares bf16 on
the GPU with fp32 on the CPU. That gap is the rounding floor other engines are
judged against.
"""
import argparse, pathlib, time
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--text", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--tokens", type=int, default=1536)
ap.add_argument("--positions", type=int, default=256)
a = ap.parse_args()
out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)

tok = AutoTokenizer.from_pretrained(a.model)
ids = tok(pathlib.Path(a.text).read_text())["input_ids"][: a.tokens]
assert len(ids) == a.tokens, len(ids)
pos = np.linspace(8, a.tokens - 1, a.positions).astype(np.int32)
np.array(ids, np.int32).tofile(out / "tokens.i32"); pos.tofile(out / "positions.i32")

def run(dev, dt):
    m = AutoModelForCausalLM.from_pretrained(a.model, dtype=dt, trust_remote_code=True).to(dev).eval()
    print(dev, dt, type(m).__module__, "attention:", m.config._attn_implementation)
    t = time.time()
    with torch.no_grad():
        h = m.model(input_ids=torch.tensor([ids], device=dev)).last_hidden_state[0, torch.tensor(pos, device=dev).long()]
        lg = m.lm_head(h).float().cpu().numpy()
    print(f"  {time.time()-t:.1f} s"); del m
    return lg

def compare(r, x, name):
    lr = torch.log_softmax(torch.tensor(r), -1); lx = torch.log_softmax(torch.tensor(x), -1)
    kl = (lr.exp() * (lr - lx)).sum(-1)
    print(f"{name}: same top token {100*(r.argmax(-1)==x.argmax(-1)).mean():.1f}%  KL mean {kl.mean():.2e} max {kl.max():.2e}")

ref = run("cpu", torch.float32); ref.astype(np.float32).tofile(out / "ref_fp32.f32")
compare(ref, run("mps", torch.bfloat16), "bf16 on GPU against fp32 on CPU")
