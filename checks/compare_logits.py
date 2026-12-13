"""Compare an engine's logits with the fp32 reference."""
import sys, numpy as np, torch
ref, x = (np.fromfile(p, np.float32) for p in sys.argv[1:3]); V = 128000
ref, x = ref.reshape(-1, V), x.reshape(-1, V); assert ref.shape == x.shape, (ref.shape, x.shape)
lr, lx = (torch.log_softmax(torch.tensor(t), -1) for t in (ref, x)); kl = (lr.exp() * (lr - lx)).sum(-1)
print(f"{sys.argv[3] if len(sys.argv) > 3 else 'engine'}: same top token {100*(ref.argmax(-1)==x.argmax(-1)).mean():.1f}%  KL mean {kl.mean():.2e} max {kl.max():.2e}")
