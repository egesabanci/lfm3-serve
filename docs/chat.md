# Chat

```bash
./chat                          # start empty
./chat report.pdf notes.txt     # start with files
```

| Option | What it does |
|---|---|
| `--system "..."` | sets the system prompt |
| `--no-think` | answers without thinking first |
| `--gpu-only` | doesn't use the Neural Engine |

## Files

Type `@` and a path anywhere in a message, or use `/file`. Text files and PDFs work. The chat shows how many tokens a file has and how long reading will take.

| File size | Reading time |
|---|---|
| 8K tokens | 6 s |
| 64K tokens | about 1 min |
| 128K tokens | about 3 min |
| 262K tokens | about 10.5 min |

A text is read once. Follow-up questions only read what is new.

## Keys

| Key | What it does |
|---|---|
| Enter | send |
| Esc, then Enter | new line |
| Tab | complete commands and paths |
| Ctrl+C | stop reading or writing |
| Ctrl+D | leave |

## Commands

| Command | What it does |
|---|---|
| `/help` | lists all commands |
| `/file report.pdf notes.txt` | attaches files |
| `/files` | lists files waiting for your next message |
| `/new` | starts over with an empty chat |
| `/undo` | takes back the last question and answer |
| `/retry` | answers the last question again, or continues a stopped reading |
| `/think on`, `off`, `show`, `hide` | controls the model's thinking |
| `/thoughts` | shows the thinking behind the last answer |
| `/set temp 0.7` | changes a setting. `/set` alone lists them |
| `/greedy` | always picks the best token, fastest with guessing |
| `/system ...` | sets the system prompt. `/system off` clears it |
| `/copy`, `/copy code` | copies the last answer, or only its code |
| `/save name`, `/open name`, `/chats` | saves, opens and lists chats |
| `/stats` | shows speed, memory and context |
| `/clear` | clears the screen |
| `/quit` | leaves and frees the memory |

## Settings

| Setting | Default | Range |
|---|---|---|
| `temp` | 0.1 | 0 to 2 |
| `top_k` | 50 | 0 to 1,000 |
| `penalty` | 1.1 | 1 to 2 |
| `max` | 16,384 tokens per answer | 1 to 32,768 |
| `guess` | on | on or off |

The first three defaults are Liquid's own recommendations.

## One question from the shell

```bash
.venv-mlx/bin/python run.py "What is this about?" --file notes.txt
```

`--max-new 500` limits the answer, `--no-guess` writes one token at a time, and `--gpu-only` skips the Neural Engine. `run.py` reads text files only.
