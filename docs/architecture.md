# Architecture

## The model

LFM3-1.7B has 24 layers of three kinds:

```
layer  0         4         8         12        16        20     23
       C  C  G  C  S  C  G  C  S  C  G  C  S  C  G  C  S  C  G  C  S  C  G  C
```

| | Layers | Looks at | Cost with a long context |
|---|---|---|---|
| **C**, short conv | 13 | the last 7 tokens | stays the same |
| **S**, sliding attention | 5 | the last 256 tokens | stays the same |
| **G**, global attention | 6 | everything | grows with every token |

So the work splits in two. Most layers never get slower, and six layers cause nearly all of the cost of a long context.

## Reading a prompt: two chips

A prompt is read in chunks of 2,048 tokens.

- **Neural Engine:** conv layers, sliding attention and all MLPs, as six Core ML models with 16-bit weights. One chunk takes about 0.95 s at any length.
- **GPU:** global attention, with our own Metal kernel.

The chips take turns. They don't work at the same time yet. The first chunk and a short last one run on the GPU alone.

**Layer 22 does less.** It is the last global layer, so only the newest tokens need its result. While reading, it stores its keys and values for every token, but computes attention for the last 8 tokens of a chunk only. That removes one sixth of all global attention without changing the answer.

## The kernels

`engine/kernels_attn.py` has three Metal kernels for global attention. They read the 8-bit cache directly, without unpacking it first.

| Kernel | Used for |
|---|---|
| A1 | reading a chunk of the prompt |
| A2 | writing 1 token |
| A3 | checking 2 to 8 tokens at once |

With a full context, A2 takes 3.55 ms per layer and A3 takes 8.67 ms for 8 tokens. So checking 8 tokens costs about as much attention time as writing 2.5.

## The cache

- **Global layers:** keys and values in 8 bits, in one fixed block of memory. About half the size of 16 bits, and never copied while it grows.
- **Conv and sliding layers:** only the last few tokens, so they are tiny.

`engine/session.py` keeps a conversation in this cache. The global part can be cut at any token. The small local part is saved at the end of every prompt. That's why follow-up questions, `/undo` and `/retry` only read what is new, and why a stopped reading can continue.

## Guessing

The engine looks for the last few tokens earlier in the text and guesses that the same words follow again. It then checks up to 7 guesses together with the next token, in one step.

Right guesses are free tokens. Wrong ones are rolled back exactly, so guessing doesn't change which words are likely, only the speed. If the guesses don't earn back their cost, the engine pauses them and tries again every 16 tokens.

## Files

| Path | What it is |
|---|---|
| `chat`, `chat.py` | the terminal chat |
| `run.py` | one question, one answer |
| `engine/weights.py` | loads Liquid's 4-bit GGUF into MLX without changing the weights |
| `engine/prompt.py` | reads a chunk on the GPU |
| `engine/ne/` | builds and runs the Neural Engine part |
| `engine/kernels_attn.py` | the Metal kernels |
| `engine/cache.py` | the 8-bit global cache and rollback caches |
| `engine/runtime.py` | model patching, guessing and greedy writing |
| `engine/session.py` | a conversation that stays in the cache |
