# Development

Run everything from the repo folder with `.venv-mlx/bin/python`. Only run one thing at a time: two models at once slow each other down and fill the memory.

## Tests

| Script | What it checks |
|---|---|
| `checks/session_check.py text.txt` | continuing, going back and stopping leave the same state as a fresh read. Run this after every change |
| `checks/split_check.py` | both chips against the GPU alone |
| `checks/prompt_skip.py` | the shorter path through layer 22 |
| `checks/ne_segment.py`, `ne_error.py`, `ne_logits.py` | accuracy of the Neural Engine part |
| `checks/ane_range_check.py` | nothing overflows in 16 bits on very different texts |
| `checks/full_run.py` | one real long prompt with four hidden facts. About 11 minutes at full length |

## Benchmarks

| Script | What it measures |
|---|---|
| `bench/quick.py` | predicts full-length speed in about a minute |
| `bench/guessing.py text.txt` | how much guessing helps |
| `bench/mlx_e2e.py` | plain MLX, as a baseline |
| `probes/` | small hardware experiments: raw speed, attention kernels, the Neural Engine |

## Neural Engine files

The first long text builds them in `models/ane/prompt/` (2.5 GB, about 2 minutes). Delete that folder after changing anything in `engine/ne/`, and they are built again.

## Comparison setup

This is only needed to compare with Liquid's own code or with llama.cpp.

```bash
# Liquid's own code as the reference
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch transformers huggingface_hub safetensors numpy sentencepiece gguf

# llama.cpp b344b48
git clone https://github.com/ggml-org/llama.cpp third_party/llama.cpp && cd third_party/llama.cpp && git checkout b344b48
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF
cmake --build build -j 5 --target llama-bench llama-cli llama-server && cd ../..

# The full-precision model for llama.cpp (3.2 GB)
PYTHONPATH=third_party/llama.cpp/gguf-py .venv/bin/python third_party/llama.cpp/convert_hf_to_gguf.py models/LFM3-1.7B --outtype bf16 --outfile models/gguf/LFM3-1.7B-BF16.gguf
```

## Images

`docs/assets/src/banner.py` draws the banner, and `docs/assets/src/speed.html` is the chart. Update the chart when the numbers in `results/` change.

## Next ideas

1. Run both chips at the same time while reading. Estimate: 8 to 9 minutes for a full prompt.
2. Test answer quality at long context.
3. An OpenAI-compatible endpoint, and prompts saved on disk.
4. Faster checking of guessed tokens.
