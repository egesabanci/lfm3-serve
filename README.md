# lfm3-serve

Runs LFM3-1.7B with its full 262,144-token context on a MacBook Pro with an M3 and 16 GB of memory. It uses custom Metal kernels on the GPU and runs the model's local layers on the Neural Engine.

## Use it

```sh
./chat                              # chat in the terminal
./chat report.pdf                   # chat about a file
.venv-mlx/bin/python run.py "What is this about?" --file report.txt      # one question, one answer
```

In the chat, `/help` lists all commands. The most useful ones: `@file` attaches a file, `/think off` skips the thinking, `/retry`, `/undo`, `/save`, `/stats`. Ctrl+C stops reading or writing, and `/retry` continues a stopped reading.

A conversation stays in memory, so each new question only reads what is new.

## Results

One real prompt of 261,632 tokens (the LFM3 paper plus llama.cpp's docs and code):

| | Measured |
|---|---|
| Reading the prompt | 632.9 s (10.5 min), 413 tokens/s |
| Writing with a full context | 35.2 tokens/s with guessing, about 26 without |
| Peak GPU memory | 3.50 GB, plus about 2.5 GB of weights for the Neural Engine |
| Extra swap, slowdown from heat | none |
| Hidden facts found | 3 of 4 found in the thinking trace; the 512-token limit cut off before the fourth fact and final answer |

Tokens per second against llama.cpp (QAD-Q4_0 on the same Mac):

| Context | Reading, ours | Reading, llama.cpp | Writing, ours | Writing, llama.cpp |
|---|---|---|---|---|
| 8K | 1,396 | 861 | ~61 | 66 |
| 32K | 1,262 | 676 | ~53 | 55 |
| 64K | 987 | 504 | 46 | 38 |
| 262K | **413** | ~200 | **26** | ~13 to 16 |

Values with ~ are predicted from smaller runs. Writing is without guessing. llama.cpp was never run at 262K.

Guessing takes the next tokens from the text so far and checks 8 at once. It helps when the answer repeats the prompt: quoting a text runs at 330 tokens/s instead of 61, a free story at about the normal speed.

## How it works

- **Weights:** Liquid's own 4-bit weights (QAD-Q4_0), loaded into MLX without changing them.
- **Reading, two chips:** the Neural Engine runs the conv layers, the sliding attention and the MLPs. The GPU runs the global attention.
- **Reading, less work:** in layer 22 only the last tokens need attention, because nothing later uses the rest. That removes 1/6 of all global attention, with the same result.
- **Global attention:** own Metal kernels for reading (A1), writing one token (A2) and checking 8 tokens (A3). They read an 8-bit cache directly.

| Path | What it is |
|---|---|
| `chat.py`, `run.py` | the chat and the one-question command |
| `engine/session.py` | a conversation that stays in the cache |
| `engine/kernels_attn.py` | the Metal kernels |
| `engine/ne/` | the Neural Engine part |
| `checks/` | correctness tests |
| `results/` | the raw measurements behind the numbers above |
| `docs/LESSONS.md` | hardware facts, traps, and ideas that didn't work |

## Known gaps

- Answer quality at long context isn't properly tested. The evidence so far: the next 48 tokens were identical to the GPU-only path at 8K and 16K, and 3 of 4 facts at 262K.
- Below about 32K, writing is slightly slower than llama.cpp, unless guessing helps.
- One request at a time, text only, no server yet.

## Next ideas

1. Run both chips at the same time while reading. Estimate: 8 to 9 minutes for a full prompt.
2. Faster checking of guessed tokens.
3. An OpenAI-compatible endpoint, and prompts saved on disk.
4. A proper quality test at long context.

## Setup from scratch

Python 3.12 environment in `.venv-mlx` with `mlx==0.32.5 mlx-vlm==0.8.4 coremltools gguf transformers prompt_toolkit pypdf`. Put `LiquidAI/LFM3-1.7B` in `models/LFM3-1.7B` and `LFM3-1.7B-QAD-Q4_0.gguf` in `models/gguf/`. The first long prompt builds the Neural Engine files in `models/ane/` (2.5 GB, about 2 minutes).

### Only for the comparison tests

These aren't needed for the chat, so they were deleted after round 1:

```sh
# Liquid's own code as the reference, and the full-precision model for llama.cpp (3.2 GB)
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch transformers huggingface_hub safetensors numpy sentencepiece gguf
PYTHONPATH=third_party/llama.cpp/gguf-py .venv/bin/python third_party/llama.cpp/convert_hf_to_gguf.py models/LFM3-1.7B --outtype bf16 --outfile models/gguf/LFM3-1.7B-BF16.gguf

# llama.cpp b344b48 goes in third_party/llama.cpp
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF
cmake --build build -j 5 --target llama-bench llama-cli llama-server llama-perplexity llama-batched-bench
```

The scripts in `probes/ane/` need `coremltools`, which is in `.venv-mlx`.
