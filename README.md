<p align="center">
  <img src="docs/assets/banner.png" alt="lfm3-serve: 262,144 tokens of context on a 16 GB MacBook. Flowing ribbons drawn with 262,144 dots, one for each token." width="100%">
</p>

<p align="center">
  <a href="#quickstart"><strong>Quickstart</strong></a>
  &nbsp;&middot;&nbsp;
  <a href="docs/performance.md"><strong>Performance</strong></a>
  &nbsp;&middot;&nbsp;
  <a href="docs/architecture.md"><strong>How it works</strong></a>
</p>

# lfm3-serve

A terminal chat and a small inference engine for **LFM3-1.7B**, Liquid AI's 1.7B text model. It is made for this one model and one goal: use the full 262,144-token context on a MacBook with 16 GB of memory.

- **The whole context, for real:** a prompt of 261,632 tokens was read in 10.5 minutes, with 3.5 GB of GPU memory at the peak and no extra swap.
- **Two chips:** the Neural Engine runs the local layers, the GPU runs global attention with its own Metal kernels. From 8K to 64K tokens, they read 1.6 to 2 times as fast as llama.cpp.
- **Read once:** a conversation stays in memory. After a 92,000-token PDF, the next question was read in 0.7 s.
- **Guessing:** the engine guesses the next tokens from the text so far and checks up to 8 at once. Quoting a text runs at about 300 tokens per second instead of 50.

## Speed

With a full context, it writes 27 tokens per second, and plain MLX writes 16. Guessing brought that to 35 in a real run.

<p align="center">
  <img src="docs/assets/speed.png" alt="Speed in tokens per second, measured on one MacBook Pro with an M3 and 16 GB. Reading a prompt of 8K tokens: lfm3-serve 1,396, llama.cpp 861. 32K: 1,262 and 676. 64K: 987 and 504. Writing with a full context: lfm3-serve 35 with guessing and 27 without, plain MLX 16. All with the same 4-bit weights." width="100%">
</p>

All numbers, how they were measured, and what is still unproven are in [Performance](docs/performance.md).

## Quickstart

You need [uv](https://docs.astral.sh/uv/) and about 8 GB of free disk space.

```bash
git clone https://github.com/egesabanci/lfm3-serve && cd lfm3-serve
uv venv --python 3.12 .venv-mlx
uv pip install --python .venv-mlx/bin/python -r requirements.txt
```

Download the model and Liquid's own 4-bit weights:

```bash
.venv-mlx/bin/hf download LiquidAI/LFM3-1.7B --local-dir models/LFM3-1.7B
.venv-mlx/bin/hf download LiquidAI/LFM3-1.7B-GGUF LFM3-1.7B-QAD-Q4_0.gguf --local-dir models/gguf
```

Start a chat, with or without a file:

```bash
./chat
./chat report.pdf
```

Or ask one question:

```bash
.venv-mlx/bin/python run.py "What is this about?" --file notes.txt
```

The first long text takes about 2 minutes longer, because it prepares the Neural Engine files once.

## Chat

Attach text files or PDFs by typing `@report.pdf` anywhere in a message. Ctrl+C stops reading or writing, and `/retry` continues a stopped reading where it left off. Chats can be saved and opened again, and `/undo` takes back the last question. The [Chat](docs/chat.md) guide lists every command.

<p align="center">
  <img src="docs/assets/chat.png" alt="A real chat about Liquid's 88-page LFM3 report. The model reads 92,431 tokens in 1 minute 54 seconds and answers with a table of the six released models. The follow-up question reads only 258 new tokens, in 0.7 seconds." width="100%">
</p>

## Docs

| Guide | What it covers |
|---|---|
| [Chat](docs/chat.md) | Every command, setting and option |
| [Performance](docs/performance.md) | Speed, memory and accuracy, measured |
| [Architecture](docs/architecture.md) | The two chips, the kernels, the cache and guessing |
| [Lessons](docs/LESSONS.md) | Hardware facts, traps, and ideas that didn't work |
| [Development](docs/development.md) | Tests, benchmarks and the comparison setup |

## Limits

- Answer quality at very long context isn't properly tested yet. Double-check important answers from huge files.
- With short prompts, llama.cpp writes slightly faster, unless guessing helps.
- Text only, one conversation at a time, no server yet.

## Requirements

A Mac with Apple silicon, 16 GB of memory and Python 3.12. Everything was built and measured on one MacBook Pro with an M3 and macOS 26. Other chips are untested.

## License

The model weights aren't part of this repo. They come from Liquid AI under the [LFM Open License v1.0](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/main/LICENSE).
