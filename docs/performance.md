# Performance

Everything here was measured on one MacBook Pro with an M3 (10 GPU cores) and 16 GB of memory, running macOS 26. All engines used the same 4-bit weights, `LFM3-1.7B-QAD-Q4_0`. The raw files are in [`results/`](../results).

## One real full-length prompt

The prompt was the LFM3 paper plus llama.cpp's docs and code, 261,632 tokens in total.

| | Measured |
|---|---|
| Reading | 632.9 s (10.5 min), 413 tokens/s |
| Writing 512 tokens | 35.2 tokens/s with guessing, 270 of 887 guesses right |
| Peak GPU memory | 3.50 GB, plus about 2.5 GB of weights for the Neural Engine |
| Extra swap, heat warnings | none |

## Reading

Tokens per second from the first token to the given length:

| Prompt | lfm3-serve | Time | llama.cpp |
|---|---|---|---|
| 8K | **1,396** | 6 s | 861 |
| 32K | **1,262** | 26 s | 676 |
| 64K | **987** | 66 s | 504 |
| 128K | **681** | 3.2 min | not measured |
| 192K | **514** | 6.4 min | not measured |
| 262K | **413** | 10.5 min | not measured |

Longer prompts are slower per token, because global attention looks back at everything before it.

For a full prompt we only have predictions for the others, made from shorter runs: 15.8 minutes for plain MLX, 21 to 22 minutes for llama.cpp.

## Writing

Tokens per second without guessing, by the number of tokens already read:

| Already read | lfm3-serve | Plain MLX | llama.cpp |
|---|---|---|---|
| 0 | 63 | 63 | |
| 8K | | | 66 |
| 32K | | | 55 |
| 64K | **46** | 39 | 38 |
| 128K | **37** | 28 | |
| 258K | **27** | 16 | |

Empty cells weren't measured. With short prompts, llama.cpp is slightly faster.

### With guessing

| Task | Without | With |
|---|---|---|
| Quoting a text, 7,212 tokens read | 52 | **298** |
| Writing a free story | 56 | 56 |

Guessing helps when the answer repeats something from the text. When the guesses don't pay off, the engine pauses them. Run it yourself with `bench/guessing.py`.

## Accuracy

What we know:

- **Same answer as llama.cpp:** on one prompt of 9,700 tokens, our engine on both chips, our engine on the GPU alone, and llama.cpp gave the same 67 tokens.
- **Both chips against the GPU alone:** on four real prompts, the top token was always the same and the KL divergence was about 1e-4. A near tie between two words can still turn out differently.
- **Full length:** 4 facts were hidden in the 261,632-token prompt. The model had found 3 of them when the 512-token limit cut it off. The fourth is unknown.

What we don't know: how good the answers are at long context in general. There is no proper quality test yet.

Keep thinking on when accuracy matters. With `/think off`, the model made up a model name in a question about the LFM3 report. With thinking on, the list was right.
