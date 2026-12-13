# Step 0 BF16 Diagnostic Summary (LFM3-1.7B)

- Model: `models/LFM3-1.7B` (`bfloat16` on `mps`)
- Swap before: `vm.swapusage: total = 3072.00M  used = 1964.31M  free = 1107.69M  (encrypted)`
- Swap after:  `vm.swapusage: total = 3072.00M  used = 1964.31M  free = 1107.69M  (encrypted)`

## code_tool @ 8192 tokens (prefill 23.12s = 354.3 tok/s, needle recall 1/4)
- Answer preview: ` `CALIBRATION_TOKEN_ALPHA = "cobalt-7419"` (verified in File: services/indexer_0006.py / CI-LOG #0005) 2. `RECOVERY_PORT_B`
- Swap: `vm.swapusage: total = 3072.00M  used = 1964.31M  free = 1107.69M  (encrypted)`

### 1. Gates (raw vs relative `g/max_h`, per-token, 64-tile, KV-group)
| Layer | Raw p50 | Rel<0.05 (tok) | Rel<0.10 (tok) | Rel<0.05 (tile64) | Rel<0.10 (KVgrp tok) | Rel<0.10 (KVgrp tile64) |
|---:|---:|---:|---:|---:|---:|---:|
| L02 | 0.443 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| L06 | 0.531 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| L10 | 0.562 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| L14 | 0.432 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| L18 | 0.387 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| L22 | 0.420 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

### 2. 64-Token Block Sparsity (fraction of causal blocks for 90/95/99% mass)
| Layer | Sink(B0) | Head 90/95/99% | KVgrp Union 90/95/99% | Far>=2K Union 95% | Far>=8K Union 95% | Mass <256 / 256-2K / 2K-8K / >=8K |
|---:|---:|---|---|---:|---:|---|
| L02 | 0.077 | 0.29/0.38/0.55 | 0.62/0.71/0.81 | 0.92 | -1.00 | 0.55/0.23/0.26/0.00 |
| L06 | 0.070 | 0.27/0.38/0.61 | 0.54/0.67/0.88 | 0.79 | -1.00 | 0.36/0.35/0.34/0.00 |
| L10 | 0.050 | 0.32/0.43/0.67 | 0.54/0.67/0.86 | 0.73 | -1.00 | 0.25/0.33/0.48/0.00 |
| L14 | 0.061 | 0.23/0.34/0.59 | 0.38/0.53/0.79 | 0.63 | -1.00 | 0.34/0.33/0.38/0.00 |
| L18 | 0.240 | 0.73/0.85/0.97 | 0.77/0.88/0.98 | 0.89 | -1.00 | 0.09/0.32/0.67/0.00 |
| L22 | 0.084 | 0.34/0.47/0.73 | 0.51/0.66/0.87 | 0.74 | -1.00 | 0.30/0.35/0.41/0.00 |

### 3. Key Bounds (64-token blocks, averaged over 6 global layers)
| Bound Method | ProvSkip(All) | ProvSkip(Far>=2K) | Top10% Mass | Top20% Mass | KVgrp Top10% | KVgrp Top20% | Needle Top10% Recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| `full_minmax` | 0.000 | 0.000 | 0.529 | 0.664 | 0.481 | 0.621 | 0.839 |
| `nope_minmax_plus_rope_norm` | 0.000 | 0.000 | 0.429 | 0.574 | 0.412 | 0.552 | 0.813 |
| `nope_only_minmax` | 0.003 | 0.003 | 0.422 | 0.565 | 0.402 | 0.546 | 0.802 |
| `full_sphere` | 0.000 | 0.000 | 0.505 | 0.645 | 0.466 | 0.606 | 0.676 |
| `nope_sphere_plus_rope_norm` | 0.000 | 0.000 | 0.419 | 0.564 | 0.398 | 0.540 | 0.641 |

### 4. XAttention Proxy (per KV-group) & KV Quantization Simulation (6-layer avg)
- XAttention `stride_8` mass captured: Top10%=0.491, Top20%=0.632, Top30%=0.731, Top40%=0.797
- XAttention `stride_16` mass captured: Top10%=0.485, Top20%=0.628, Top30%=0.725, Top40%=0.792
- Outlier max/rms: K_nope=8.03, K_rope=8.29, V=20.67
- KV quant cos / rel_L2: Q8=0.99999/0.0050 | NaiveQ4=0.99541/0.0904 | KIVI-Q4=0.99876/0.0360 | Hadamard-Q4=0.99721/0.0707

## prose @ 8192 tokens (prefill 21.28s = 384.9 tok/s, needle recall 2/4)
- Answer preview: ` Northern Observatory Elevation: **2,847 meters** (Section 7, Field Record Alpha) 2. Harbor Master Ledger Code: **MARE-6192** (Section 22, Field Record Beta) 3. Botanical`
- Swap: `vm.swapusage: total = 3072.00M  used = 1964.31M  free = 1107.69M  (encrypted)`

### 1. Gates (raw vs relative `g/max_h`, per-token, 64-tile, KV-group)
| Layer | Raw p50 | Rel<0.05 (tok) | Rel<0.10 (tok) | Rel<0.05 (tile64) | Rel<0.10 (KVgrp tok) | Rel<0.10 (KVgrp tile64) |
|---:|---:|---:|---:|---:|---:|---:|
| L02 | 0.430 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| L06 | 0.535 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| L10 | 0.547 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| L14 | 0.422 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| L18 | 0.385 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| L22 | 0.438 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

### 2. 64-Token Block Sparsity (fraction of causal blocks for 90/95/99% mass)
| Layer | Sink(B0) | Head 90/95/99% | KVgrp Union 90/95/99% | Far>=2K Union 95% | Far>=8K Union 95% | Mass <256 / 256-2K / 2K-8K / >=8K |
|---:|---:|---|---|---:|---:|---|
| L02 | 0.058 | 0.35/0.44/0.59 | 0.70/0.76/0.83 | 0.92 | -1.00 | 0.54/0.24/0.26/0.00 |
| L06 | 0.097 | 0.31/0.41/0.63 | 0.57/0.68/0.87 | 0.80 | -1.00 | 0.39/0.30/0.36/0.00 |
| L10 | 0.066 | 0.38/0.49/0.71 | 0.59/0.70/0.87 | 0.75 | -1.00 | 0.27/0.31/0.49/0.00 |
| L14 | 0.069 | 0.25/0.35/0.58 | 0.42/0.54/0.78 | 0.64 | -1.00 | 0.42/0.28/0.34/0.00 |
| L18 | 0.296 | 0.70/0.84/0.97 | 0.75/0.87/0.98 | 0.88 | -1.00 | 0.10/0.29/0.70/0.00 |
| L22 | 0.091 | 0.34/0.46/0.71 | 0.49/0.63/0.86 | 0.73 | -1.00 | 0.35/0.34/0.36/0.00 |

### 3. Key Bounds (64-token blocks, averaged over 6 global layers)
| Bound Method | ProvSkip(All) | ProvSkip(Far>=2K) | Top10% Mass | Top20% Mass | KVgrp Top10% | KVgrp Top20% | Needle Top10% Recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| `full_minmax` | 0.000 | 0.000 | 0.526 | 0.652 | 0.479 | 0.609 | 0.878 |
| `nope_minmax_plus_rope_norm` | 0.000 | 0.000 | 0.423 | 0.551 | 0.402 | 0.525 | 0.922 |
| `nope_only_minmax` | 0.001 | 0.002 | 0.421 | 0.546 | 0.403 | 0.526 | 0.896 |
| `full_sphere` | 0.000 | 0.000 | 0.510 | 0.639 | 0.474 | 0.603 | 0.798 |
| `nope_sphere_plus_rope_norm` | 0.000 | 0.000 | 0.410 | 0.543 | 0.391 | 0.520 | 0.858 |

### 4. XAttention Proxy (per KV-group) & KV Quantization Simulation (6-layer avg)
- XAttention `stride_8` mass captured: Top10%=0.481, Top20%=0.605, Top30%=0.696, Top40%=0.764
- XAttention `stride_16` mass captured: Top10%=0.476, Top20%=0.601, Top30%=0.691, Top40%=0.759
- Outlier max/rms: K_nope=7.91, K_rope=8.51, V=20.59
- KV quant cos / rel_L2: Q8=0.99999/0.0049 | NaiveQ4=0.99547/0.0913 | KIVI-Q4=0.99857/0.0394 | Hadamard-Q4=0.99720/0.0726

## code_tool @ 32768 tokens (prefill 67.42s = 486.0 tok/s, needle recall 3/4)
- Answer preview: ` CALIBRATION_TOKEN_ALPHA = "cobalt-7419" 2. RECOVERY_PORT_BETA = 58342 3. ARCHIVE_SHARD_GAMMA = "kestrel-904`
- Swap: `vm.swapusage: total = 3072.00M  used = 1964.31M  free = 1107.69M  (encrypted)`

### 1. Gates (raw vs relative `g/max_h`, per-token, 64-tile, KV-group)
| Layer | Raw p50 | Rel<0.05 (tok) | Rel<0.10 (tok) | Rel<0.05 (tile64) | Rel<0.10 (KVgrp tok) | Rel<0.10 (KVgrp tile64) |
|---:|---:|---:|---:|---:|---:|---:|
| L02 | 0.443 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| L06 | 0.523 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| L10 | 0.578 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| L14 | 0.438 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| L18 | 0.385 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| L22 | 0.438 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

### 2. 64-Token Block Sparsity (fraction of causal blocks for 90/95/99% mass)
| Layer | Sink(B0) | Head 90/95/99% | KVgrp Union 90/95/99% | Far>=2K Union 95% | Far>=8K Union 95% | Mass <256 / 256-2K / 2K-8K / >=8K |
|---:|---:|---|---|---:|---:|---|
| L02 | 0.040 | 0.32/0.41/0.61 | 0.64/0.72/0.84 | 0.88 | 0.86 | 0.44/0.11/0.15/0.35 |
| L06 | 0.050 | 0.25/0.36/0.61 | 0.50/0.65/0.87 | 0.77 | 0.77 | 0.32/0.16/0.23/0.33 |
| L10 | 0.046 | 0.27/0.37/0.60 | 0.46/0.59/0.80 | 0.68 | 0.66 | 0.24/0.13/0.26/0.43 |
| L14 | 0.042 | 0.20/0.30/0.55 | 0.34/0.48/0.75 | 0.58 | 0.59 | 0.31/0.16/0.28/0.29 |
| L18 | 0.113 | 0.79/0.88/0.97 | 0.81/0.90/0.98 | 0.90 | 0.90 | 0.05/0.11/0.34/0.58 |
| L22 | 0.058 | 0.30/0.43/0.70 | 0.46/0.61/0.84 | 0.70 | 0.69 | 0.25/0.18/0.26/0.37 |

### 3. Key Bounds (64-token blocks, averaged over 6 global layers)
| Bound Method | ProvSkip(All) | ProvSkip(Far>=2K) | Top10% Mass | Top20% Mass | KVgrp Top10% | KVgrp Top20% | Needle Top10% Recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| `full_minmax` | 0.000 | 0.000 | 0.528 | 0.656 | 0.493 | 0.620 | 0.858 |
| `nope_minmax_plus_rope_norm` | 0.000 | 0.000 | 0.429 | 0.567 | 0.411 | 0.546 | 0.814 |
| `nope_only_minmax` | 0.003 | 0.003 | 0.423 | 0.560 | 0.405 | 0.537 | 0.819 |
| `full_sphere` | 0.000 | 0.000 | 0.511 | 0.643 | 0.478 | 0.607 | 0.793 |
| `nope_sphere_plus_rope_norm` | 0.000 | 0.000 | 0.420 | 0.561 | 0.402 | 0.540 | 0.716 |

### 4. XAttention Proxy (per KV-group) & KV Quantization Simulation (6-layer avg)
- XAttention `stride_8` mass captured: Top10%=0.503, Top20%=0.643, Top30%=0.737, Top40%=0.806
- XAttention `stride_16` mass captured: Top10%=0.498, Top20%=0.638, Top30%=0.733, Top40%=0.803
- Outlier max/rms: K_nope=8.20, K_rope=9.33, V=20.63
- KV quant cos / rel_L2: Q8=0.99999/0.0049 | NaiveQ4=0.99534/0.0904 | KIVI-Q4=0.99906/0.0292 | Hadamard-Q4=0.99726/0.0679

## prose @ 32768 tokens (prefill 67.28s = 487.1 tok/s, needle recall 3/4)
- Answer preview: ` Northern Observatory Elevation: 2,847 meters above sea level. 2. Harbor Master Ledger Code: MARE-6192. 3. Botanical Vault Specimen ID: FLORA-4805. 4. Eastern Tunnel`
- Swap: `vm.swapusage: total = 3072.00M  used = 1964.31M  free = 1107.69M  (encrypted)`

### 1. Gates (raw vs relative `g/max_h`, per-token, 64-tile, KV-group)
| Layer | Raw p50 | Rel<0.05 (tok) | Rel<0.10 (tok) | Rel<0.05 (tile64) | Rel<0.10 (KVgrp tok) | Rel<0.10 (KVgrp tile64) |
|---:|---:|---:|---:|---:|---:|---:|
| L02 | 0.430 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| L06 | 0.531 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| L10 | 0.562 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| L14 | 0.430 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| L18 | 0.383 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| L22 | 0.447 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

### 2. 64-Token Block Sparsity (fraction of causal blocks for 90/95/99% mass)
| Layer | Sink(B0) | Head 90/95/99% | KVgrp Union 90/95/99% | Far>=2K Union 95% | Far>=8K Union 95% | Mass <256 / 256-2K / 2K-8K / >=8K |
|---:|---:|---|---|---:|---:|---|
| L02 | 0.032 | 0.38/0.47/0.64 | 0.70/0.76/0.85 | 0.89 | 0.89 | 0.43/0.11/0.15/0.36 |
| L06 | 0.084 | 0.28/0.38/0.61 | 0.53/0.66/0.86 | 0.81 | 0.79 | 0.34/0.15/0.19/0.37 |
| L10 | 0.062 | 0.30/0.41/0.64 | 0.50/0.61/0.82 | 0.69 | 0.67 | 0.23/0.11/0.27/0.45 |
| L14 | 0.052 | 0.21/0.31/0.54 | 0.36/0.49/0.75 | 0.58 | 0.58 | 0.33/0.14/0.28/0.29 |
| L18 | 0.141 | 0.79/0.89/0.98 | 0.82/0.91/0.98 | 0.91 | 0.91 | 0.05/0.10/0.33/0.61 |
| L22 | 0.069 | 0.32/0.45/0.70 | 0.47/0.62/0.85 | 0.71 | 0.71 | 0.25/0.17/0.26/0.36 |

### 3. Key Bounds (64-token blocks, averaged over 6 global layers)
| Bound Method | ProvSkip(All) | ProvSkip(Far>=2K) | Top10% Mass | Top20% Mass | KVgrp Top10% | KVgrp Top20% | Needle Top10% Recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| `full_minmax` | 0.000 | 0.000 | 0.530 | 0.645 | 0.495 | 0.610 | 0.936 |
| `nope_minmax_plus_rope_norm` | 0.000 | 0.000 | 0.423 | 0.540 | 0.406 | 0.523 | 0.993 |
| `nope_only_minmax` | 0.002 | 0.002 | 0.421 | 0.537 | 0.404 | 0.518 | 0.967 |
| `full_sphere` | 0.000 | 0.000 | 0.531 | 0.652 | 0.499 | 0.617 | 0.888 |
| `nope_sphere_plus_rope_norm` | 0.000 | 0.000 | 0.424 | 0.547 | 0.403 | 0.524 | 0.966 |

### 4. XAttention Proxy (per KV-group) & KV Quantization Simulation (6-layer avg)
- XAttention `stride_8` mass captured: Top10%=0.482, Top20%=0.605, Top30%=0.694, Top40%=0.767
- XAttention `stride_16` mass captured: Top10%=0.477, Top20%=0.599, Top30%=0.690, Top40%=0.762
- Outlier max/rms: K_nope=8.06, K_rope=8.90, V=20.50
- KV quant cos / rel_L2: Q8=0.99999/0.0046 | NaiveQ4=0.99552/0.0869 | KIVI-Q4=0.99857/0.0374 | Hadamard-Q4=0.99758/0.0659

