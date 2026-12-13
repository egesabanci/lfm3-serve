"""Chat with LFM3-1.7B in the terminal. Start it with ./chat, then type /help."""
import os, sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parent; HERE = pathlib.Path.cwd(); sys.path.insert(0, str(ROOT))
os.environ |= {"TRANSFORMERS_VERBOSITY": "error", "TRANSFORMERS_NO_ADVISORY_WARNINGS": "1", "TOKENIZERS_PARALLELISM": "false", "TQDM_DISABLE": "1"}
import argparse, contextlib, json, logging, re, shlex, signal, subprocess, termios, time, warnings
warnings.filterwarnings("ignore"); logging.disable(logging.WARNING)
from rich import box
from rich.console import Console, Group
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.progress_bar import ProgressBar
from rich.segment import Segment
from rich.spinner import Spinner
from rich.table import Table
from rich.text import Text
from rich.theme import Theme
from prompt_toolkit import PromptSession
from prompt_toolkit.auto_suggest import AutoSuggestFromHistory
from prompt_toolkit.completion import Completer, Completion, PathCompleter
from prompt_toolkit.document import Document
from prompt_toolkit.formatted_text import HTML
from prompt_toolkit.history import FileHistory
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.styles import Style

A, B = "#8b7cf6", "#2bb8a3"                                            # violet for the model, teal for you
con = Console(theme=Theme({"a": A, "b": B, "ab": f"bold {A}", "bb": f"bold {B}", "dim": "grey50", "bad": "#e5636a", "markdown.code": f"bold {B}", "markdown.h1": f"bold {A}", "markdown.h2": f"bold {A}", "markdown.h3": f"bold {A}", "markdown.item.bullet": A, "markdown.item.number": A}), highlight=False)
CHATS = ROOT / "chats"; LIMIT = 262144
COMMANDS = {"/help": "show this list", "/file": "attach files: /file report.pdf notes.txt", "/files": "list attached files that wait for your next message", "/new": "start over with an empty chat", "/undo": "take back the last question and answer", "/retry": "answer the last question again",
            "/think": "on, off, show or hide the model's thinking", "/thoughts": "read the thinking behind the last answer", "/set": "see or change settings: /set temp 0.7", "/greedy": "always pick the best token, fastest with guessing", "/system": "set the system prompt, or clear it with /system off",
            "/copy": "copy the last answer, or its code with /copy code", "/save": "save the chat: /save name", "/open": "open a saved chat: /open name", "/chats": "list saved chats", "/stats": "speed, memory and context", "/clear": "clear the screen", "/quit": "leave (or Ctrl+D)"}
SETTINGS = {"temp": (float, 0, 2), "top_k": (int, 0, 1000), "penalty": (float, 1, 2), "max": (int, 1, 32768), "guess": (bool, 0, 1)}

def seconds_to_read(at, new):
    """Predicted from measured chunks: 1.03 s plus 29 microseconds per token already in the cache."""
    return sum((1.03 + 2.93e-5 * p) * min(1, (at + new - p) / 2048) for p in range(at, at + new, 2048))
def clock(s): return f"{s:.1f} s" if s < 10 else f"{s:.0f} s" if s < 90 else f"{int(s // 60)} min {int(s % 60):02d} s"
def bar(x, width=18): n = round(x * width); n = max(n, 1) if x > 0 else 0; return "━" * n, "━" * (width - n)

def read_file(path):
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader
        return "\n\n".join(p.extract_text() or "" for p in PdfReader(path).pages)
    raw = path.read_bytes()
    if b"\0" in raw[:4096]: raise ValueError("this doesn't look like a text file")
    return raw.decode("utf-8", errors="replace")

@contextlib.contextmanager
def quiet_keys():
    try: fd = sys.stdin.fileno(); old = termios.tcgetattr(fd)
    except (termios.error, ValueError, OSError): yield; return
    new = termios.tcgetattr(fd); new[3] &= ~termios.ECHO; termios.tcsetattr(fd, termios.TCSANOW, new)
    try: yield
    finally: termios.tcsetattr(fd, termios.TCSANOW, old)

SYMBOLS = {"times": "×", "cdot": "·", "pm": "±", "leq": "≤", "le": "≤", "geq": "≥", "ge": "≥", "neq": "≠", "ne": "≠", "approx": "≈", "infty": "∞", "rightarrow": "→", "to": "→", "Rightarrow": "⇒", "implies": "⇒", "in": "∈", "sum": "∑", "prod": "∏", "int": "∫", "partial": "∂", "nabla": "∇", "ldots": "…", "dots": "…", "cdots": "⋯", "div": "÷", "forall": "∀", "exists": "∃", "lfloor": "⌊", "rfloor": "⌋", "lceil": "⌈", "rceil": "⌉",
           "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε", "theta": "θ", "lambda": "λ", "mu": "μ", "pi": "π", "rho": "ρ", "sigma": "σ", "tau": "τ", "phi": "φ", "omega": "ω", "Delta": "Δ", "Sigma": "Σ", "Omega": "Ω", "quad": "  ", "left": "", "right": "", "displaystyle": ""}
UP, DOWN = str.maketrans("0123456789+-=()ni", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿⁱ"), str.maketrans("0123456789+-=()", "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎")
def math(m):
    t = next(g for g in m.groups() if g is not None).strip()
    for _ in range(3): t = re.sub(r"\\[dt]?frac\{([^{}]*)\}\{([^{}]*)\}", lambda f: "/".join(x if re.fullmatch(r"[\d.]+|\w", x) else f"({x})" for x in f.groups()), t); t = re.sub(r"\\sqrt\{([^{}]*)\}", lambda f: "√" + (f[1] if re.fullmatch(r"\w+", f[1]) else f"({f[1]})"), t); t = re.sub(r"\\(?:text|mathrm|mathbf|mathit|operatorname|boxed)\{([^{}]*)\}", r"\1", t)
    t = re.sub(r"\\([A-Za-z]+)", lambda f: SYMBOLS.get(f[1], f[1]), t); t = re.sub(r"\\[,;:! ]", " ", t)
    for mark, table, ok in (("^", UP, "0123456789+-=()ni"), ("_", DOWN, "0123456789+-=()")): t = re.sub(re.escape(mark) + r"(?:\{([^{}]*)\}|(\w))", lambda f: (f[1] or f[2] or "").translate(table) if all(c in ok for c in (f[1] or f[2] or "")) else f"{mark}({f[1]})" if f[1] else f[0], t)
    return re.sub(r"([*_`])", r"\\\1", t)
MATH = re.compile(r"\\\((.+?)\\\)|\\\[(.+?)\\\]|\$\$(.+?)\$\$|\$(?=\S)([^$\n]*[\\^_=][^$\n]*)(?<=\S)\$", re.S)
def md(text):
    """Markdown for the screen, with simple math as normal characters. Code stays as it is."""
    parts = re.split(r"(```.*?(?:```|\Z)|`[^`\n]+`)", text, flags=re.S); return Markdown("".join(x if i % 2 else MATH.sub(math, x) for i, x in enumerate(parts)), code_theme="monokai")

class Complete(Completer):
    def __init__(self, app): self.app, self.paths = app, PathCompleter(expanduser=True)
    def get_completions(self, doc, event):
        t = doc.text_before_cursor; word = t.split(" ")[-1]
        if t.startswith("/") and " " not in t: yield from (Completion(c, -len(t), display_meta=d) for c, d in COMMANDS.items() if c.startswith(t)); return
        if t.startswith("/set ") and t.count(" ") == 1: yield from (Completion(k + " ", -len(word), display=k) for k in SETTINGS if k.startswith(word)); return
        if t.startswith("/think "): yield from (Completion(k, -len(word)) for k in ("on", "off", "show", "hide") if k.startswith(word)); return
        if t.startswith("/open "): yield from (Completion(p.stem, -len(word)) for p in sorted(CHATS.glob("*.json")) if p.stem.startswith(word)); return
        p = word if t.startswith("/file ") else word[1:] if word.startswith("@") else None
        if p is not None: yield from self.paths.get_completions(Document(p, len(p)), event)

class Tail:
    """The last lines of something, so that a live view never grows past the screen."""
    def __init__(self, inner, lines): self.inner, self.lines = inner, lines
    def __rich_console__(self, console, options):
        for l in console.render_lines(self.inner, options.update(height=None), pad=False)[-self.lines:]: yield from l; yield Segment.line()

class Words:
    """Turns tokens into text piece by piece, also when a character spans several tokens."""
    def __init__(self, tok): self.tok, self.ids, self.p, self.r = tok, [], 0, 0
    def add(self, ids):
        self.ids += ids; d = lambda x: self.tok.decode(x, skip_special_tokens=True); a, b = d(self.ids[self.p:self.r]), d(self.ids[self.p:])
        if len(b) <= len(a) or b.endswith("�"): return ""
        self.p, self.r = self.r, len(self.ids); return b[len(a):]

def finished_blocks(s):
    """Where the last complete Markdown block ends. Never inside a code fence."""
    cut = at = 0; fence = False
    for line in s.splitlines(keepends=True):
        if line.lstrip().startswith(("```", "~~~")): fence = not fence
        at += len(line)
        if not fence and not line.strip() and line.endswith("\n"): cut = at
    return cut

class Chat:
    def __init__(self, args):
        self.args, self.messages, self.system, self.waiting, self.halt = args, [], args.system, [], False
        self.set = {"temp": 0.1, "top_k": 50, "penalty": 1.1, "max": 16384, "guess": True}; self.used, self.stopped = 0, []; self.think, self.show = not args.no_think, False
        with con.status(Text("Loading LFM3-1.7B", style="dim"), spinner="dots", spinner_style="a"):
            from transformers import AutoTokenizer
            import mlx.core as mx
            from engine.session import Session
            from engine.weights import load
            os.chdir(ROOT); t = time.perf_counter(); mx.set_cache_limit(1 << 30); self.mx, self.tok = mx, AutoTokenizer.from_pretrained("models/LFM3-1.7B")
            self.s = Session(load(), LIMIT, not args.gpu_only); self.load_time = time.perf_counter() - t; os.chdir(HERE)
        self.end_think = self.tok.convert_tokens_to_ids("</think>"); self.eos = {self.tok.eos_token_id}
        (ROOT / ".lfm3").mkdir(exist_ok=True); keys = KeyBindings()
        keys.add("enter")(lambda e: e.current_buffer.validate_and_handle()); newline = lambda e: e.current_buffer.insert_text("\n"); keys.add("escape", "enter")(newline)
        self.prompt = PromptSession(history=FileHistory(str(ROOT / ".lfm3/history")), auto_suggest=AutoSuggestFromHistory(), completer=Complete(self), complete_while_typing=True, multiline=True, key_bindings=keys, bottom_toolbar=self.toolbar, reserve_space_for_menu=6,
                                    prompt_continuation=lambda w, n, s: "  ", style=Style.from_dict({"bottom-toolbar": "noreverse #888888", "you": f"bold {B}", "v": A, "completion-menu.completion": "bg:#2a2a33 #d0d0d8", "completion-menu.completion.current": f"bg:{A} #ffffff", "completion-menu.meta.completion": "bg:#2a2a33 #8a8a94", "completion-menu.meta.completion.current": f"bg:{A} #ffffff"}))

    # what you see around the chat
    def toolbar(self):
        n = self.used; on, off = bar(n / LIMIT); w = self.s.write_stats; speed = f"  ·  {w['tokens'] / w['seconds']:.0f} tok/s" if w.get("seconds") else ""
        files = f"  ·  <b>{len(self.waiting)} file{'s' if len(self.waiting) > 1 else ''} attached</b>" if self.waiting else ""
        mode = "greedy" if self.set["temp"] == 0 else f"temp {self.set['temp']:g}"
        return HTML(f"  <v>{on}</v><style fg='#44444c'>{off}</style> {n:,} of {LIMIT:,}  ·  thinking {'on' if self.think else 'off'}  ·  {mode}{speed}{files}  ·  /help")

    def banner(self):
        t = Text.assemble(("◆ ", "a"), ("LFM3-1.7B", "ab"), ("  on this Mac", "dim"), "\n", (f"{LIMIT:,} tokens of context", ""), ("  ·  ", "dim"), ("GPU" if self.args.gpu_only else "GPU + Neural Engine", ""), ("  ·  ", "dim"), (f"ready in {self.load_time:.1f} s", "dim"), "\n\n",
                          ("@file", "b"), (" attach a file   ", "dim"), ("/help", "b"), (" commands   ", "dim"), ("Esc Enter", "b"), (" new line   ", "dim"), ("Ctrl+C", "b"), (" stop", "dim"))
        con.print(Panel(t, box=box.ROUNDED, border_style="a", padding=(0, 2), expand=False))
    def say(self, text, style="dim"): con.print(Text("  " + text, style=style))

    # prompts
    def ids(self, messages=None):
        m = ([{"role": "system", "content": self.system}] if self.system else []) + [{"role": x["role"], "content": x["content"]} for x in (self.messages if messages is None else messages)]
        return self.tok.apply_chat_template(m, add_generation_prompt=True, tokenize=True, return_dict=False, enable_thinking=self.think)
    def attach(self, name):
        p = pathlib.Path(name).expanduser(); p = p if p.is_absolute() else HERE / p
        try: text = read_file(p)
        except IsADirectoryError: self.say(f"{name} is a folder. Attach single files.", "bad"); return False
        except Exception as e: self.say(f"Can't read {name}: {e.strerror if isinstance(e, OSError) and e.strerror else e}", "bad"); return False
        n = len(self.tok.encode(text, add_special_tokens=False)); self.waiting = [x for x in self.waiting if x[:2] != (p.name, text)] + [(p.name, text, n)]; more = sum(x[2] for x in self.waiting)
        con.print(Text.assemble(("  + ", "b"), (p.name, "bold"), (f"  {n:,} tokens, about {clock(seconds_to_read(len(self.s.tokens), more))} to read", "dim")))
        return True

    # one answer
    def stop(self): return self.halt
    def read(self, ids):
        keep = self.s.reusable(ids); new = len(ids) - keep; total = seconds_to_read(keep, new); t0 = time.perf_counter(); self.halt = False
        first = new >= 2048 and self.s.use_ne and self.s.ne is None and not (ROOT / "models/ane/prompt/seg5.mlmodelc").exists()
        if first: self.say("First long text: preparing the Neural Engine, about 2 minutes, only once.")
        if new < 3000: self.s.read(ids, stop=self.stop); return
        def view(done):
            t = time.perf_counter() - t0; left = seconds_to_read(keep + done, new - done); g = Table.grid(padding=(0, 1)); g.add_row("  ", Spinner("dots", style="a"), Text("Reading", style="a"), ProgressBar(total=total, completed=total - left, width=28, complete_style=A, finished_style=B, style="grey30"), Text(f"{done:,} of {new:,} tokens", style="dim"), Text(f"{done / t:,.0f} tok/s" if done else "", style="dim"), Text(f"{clock(left)} left" if left else "", style="dim")); return g
        with Live(view(0), console=con, refresh_per_second=10, transient=True) as live: self.s.read(ids, lambda d, n: live.update(view(d)), self.stop)

    def answer(self):
        with quiet_keys(): return self._answer()
    def _answer(self):
        from engine.session import Sampler, Stopped
        ids = self.ids(); room = LIMIT - len(ids)
        if room < 64: self.say(f"This chat is too long: {len(ids):,} of {LIMIT:,} tokens. Use /undo or /new.", "bad"); self.used = len(ids); return None
        old = signal.signal(signal.SIGINT, lambda *_: setattr(self, "halt", True)); start = time.perf_counter()
        try:
            self.read(ids); first = time.perf_counter() - start; self.halt = False; words, thought, text, shown = Words(self.tok), "", "", 0; thinking = self.think; t_think = time.perf_counter(); think_time = 0; count = 0; st = {}
            sampler = Sampler(self.set["temp"], self.set["top_k"], self.set["penalty"]); print()
            def view():
                h = max(6, con.size.height - 6); speed = f"{st['tokens'] / st['seconds']:.0f} tok/s  ·  " if st.get("seconds") else ""
                line = Table.grid(padding=(0, 1)); line.add_row(" ", Spinner("dots", style="a"), Text(f"{'Thinking' if thinking else 'Writing'}  ·  {speed}{count:,} tokens  ·  Ctrl+C to stop", style="dim"))
                if thinking: body = Tail(Text(thought.strip(), style="italic dim"), h if self.show else 4)
                else: body = Tail(md(text[shown:]), h)
                return Group(body, line)
            with Live(view(), console=con, refresh_per_second=12, transient=True, vertical_overflow="crop") as live:
                for new in self.s.write(self.set["max"], sampler, self.eos, self.set["guess"], self.stop):
                    st = self.s.write_stats; count = st["tokens"]; new = [x for x in new if x not in self.eos]
                    if thinking and self.end_think in new:
                        i = new.index(self.end_think); thought += words.add(new[:i]); thinking, think_time, words, new = False, time.perf_counter() - t_think, Words(self.tok), new[i + 1:]
                        if thought.strip():
                            if self.show: live.console.print(Text(thought.strip(), style="italic dim"))
                            live.console.print(Text(f"✦ Thought for {clock(think_time)}" + ("" if self.show else "  ·  /thoughts to read it"), style="dim")); live.console.print()
                    piece = words.add(new) if new else ""
                    if thinking: thought += piece
                    else:
                        text += piece
                        if shown == 0: text = text.lstrip()
                        cut = finished_blocks(text[shown:])
                        if cut: live.console.print(md(text[shown:shown + cut])); live.console.print(); shown += cut
                    live.update(view())
            if text[shown:].strip(): con.print(md(text[shown:]))
            why = "  ·  stopped" if self.halt else f"  ·  cut off at {self.set['max']:,} tokens, see /set max" if count >= self.set["max"] else ""; r = self.s.read_stats
            hits = f"  ·  {st['right']} of {st['guessed']} guesses right" if st.get("guessed") else ""; reused = f" ({r['reused']:,} reused)" if r["reused"] else ""
            con.print(Text(f"\n{count:,} tokens  ·  {count / st['seconds'] if st.get('seconds') else 0:.0f} tok/s{hits}  ·  read {r['read']:,}{reused} in {clock(first)}{why}", style="dim")); self.thought = thought.strip(); self.used = len(self.s.tokens)
            return {"role": "assistant", "content": text.strip(), "thinking": thought.strip()}
        except Stopped: self.say(f"Stopped reading at {len(self.s.tokens):,} of {len(ids):,} tokens. /retry continues from there."); self.used = len(self.s.tokens); return None
        finally: signal.signal(signal.SIGINT, old)

    def ask(self, text):
        if self.messages and self.messages[-1]["role"] == "user": self.messages.pop(); self.waiting = self.stopped + self.waiting      # the last question was stopped while reading
        for m in re.finditer(r'(?<!\S)@("[^"]+"|\S+)', text):
            name = m[1].strip('"'); p = pathlib.Path(name).expanduser(); p = p if p.is_absolute() else HERE / p
            if p.exists():
                if not self.attach(name): return
                text = text.replace(m[0], p.name)
        docs = "".join(f'<file name="{n}">\n{t.strip()}\n</file>\n\n' for n, t, _ in self.waiting); self.messages.append({"role": "user", "content": docs + text, "shown": text, "files": [n for n, _, _ in self.waiting]})
        waiting, self.waiting = self.waiting, []; a = self.answer()
        if a: self.messages.append(a)
        else: self.stopped = waiting
    def count(self): self.used = len(self.ids()) if self.messages else 0

    # commands
    def command(self, line):
        name, _, rest = line.partition(" "); rest = rest.strip(); match = [c for c in COMMANDS if c.startswith(name)]
        name = name if name in COMMANDS else match[0] if len(match) == 1 else name
        f = getattr(self, "do_" + name[1:], None)
        if f is None: self.say(f"I don't know {name}. Try /help.", "bad")
        else: return f(rest)
    def do_help(self, _):
        t = Table(box=None, show_header=False, padding=(0, 2)); [t.add_row(Text(c, style="b"), Text(d, style="dim")) for c, d in COMMANDS.items()]
        con.print(t); self.say("Write @report.pdf in a message to attach a file. Tab completes commands and paths.")
    def do_file(self, rest):
        if not rest: return self.say("Which file? For example: /file report.pdf")
        for n in shlex.split(rest): self.attach(n)
    def do_files(self, _): [self.say(f"{n}  {c:,} tokens") for n, _, c in self.waiting] or self.say("No files are waiting.")
    def do_new(self, _): self.messages, self.waiting = [], []; self.thought = ""; self.used = 0; self.say("New chat.")
    def do_undo(self, _):
        if not self.messages: return self.say("Nothing to undo.")
        while self.messages and self.messages.pop()["role"] != "user": pass
        self.count(); self.say("Took back the last question and answer.")
    def do_retry(self, _):
        if not self.messages: return self.say("Nothing to retry.")
        last = self.messages.pop() if self.messages[-1]["role"] == "assistant" else None; a = self.answer()
        if a or last: self.messages.append(a or last)
    def do_think(self, rest):
        if rest in ("on", "off"): self.think = rest == "on"
        elif rest in ("show", "hide"): self.show = rest == "show"
        elif rest: return self.say("Use on, off, show or hide.", "bad")
        self.say(f"Thinking is {'on' if self.think else 'off'}, and {'shown in full' if self.show else 'folded'}.")
    def do_thoughts(self, _): con.print(Panel(Text(self.thought, style="italic dim"), box=box.ROUNDED, border_style="grey30", title="thinking", title_align="left")) if getattr(self, "thought", "") else self.say("The last answer has no thinking.")
    def do_set(self, rest):
        p = rest.replace("=", " ").split()
        if len(p) == 2 and p[0] in SETTINGS:
            kind, lo, hi = SETTINGS[p[0]]
            try: v = p[1].lower() in ("on", "true", "1", "yes") if kind is bool else kind(p[1]); assert lo <= v <= hi; self.set[p[0]] = v
            except (ValueError, AssertionError): return self.say(f"{p[0]} goes from {lo} to {hi}.", "bad")
        elif p: return self.say("Use: /set temp 0.7. You can change " + ", ".join(SETTINGS) + ".", "bad")
        t = Table(box=None, show_header=False, padding=(0, 2)); about = {"temp": "randomness, 0 = always the best token", "top_k": "choose from this many tokens, 0 = all", "penalty": "against repetition, 1 = off", "max": "longest answer in tokens, thinking included", "guess": "guess several tokens ahead from the text"}
        [t.add_row(Text(k, style="b"), ("on" if v else "off") if isinstance(v, bool) else f"{v:,g}" if isinstance(v, float) else f"{v:,}", Text(about[k], style="dim")) for k, v in self.set.items()]; con.print(t)
    def do_greedy(self, _): self.set |= {"temp": 0.0, "penalty": 1.0}; self.say("Greedy: always the best token, no repetition penalty. /set temp 0.1 and /set penalty 1.1 bring the defaults back.")
    def do_system(self, rest):
        if rest: self.system = None if rest == "off" else rest
        self.say(f"System prompt: {self.system or 'none'}")
    def do_copy(self, rest):
        a = next((m["content"] for m in reversed(self.messages) if m["role"] == "assistant"), None)
        if not a: return self.say("There is no answer to copy yet.")
        if rest == "code":
            code = re.findall(r"```[^\n]*\n(.*?)```", a, re.S)
            if not code: return self.say("The last answer has no code.")
            a = "\n".join(code)
        subprocess.run(["pbcopy"], input=a.encode()); self.say(f"Copied {len(a):,} characters.")
    def do_save(self, rest):
        if not self.messages: return self.say("This chat is empty.")
        name = re.sub(r"[^\w.-]+", "-", rest).strip("-.") or time.strftime("%Y-%m-%d-%H%M"); CHATS.mkdir(exist_ok=True)
        (CHATS / f"{name}.json").write_text(json.dumps({"system": self.system, "messages": self.messages}, indent=1, ensure_ascii=False))
        (CHATS / f"{name}.md").write_text("\n\n".join(f"**{'You' if m['role'] == 'user' else 'LFM3'}:** " + (m.get("shown") or m["content"]) for m in self.messages) + "\n"); self.say(f"Saved as {name} in {CHATS}")
    def do_open(self, rest):
        p = CHATS / f"{pathlib.Path(rest).name}.json"
        if not rest or not p.exists(): return self.do_chats("")
        d = json.loads(p.read_text()); self.messages, self.system, self.waiting = d["messages"], d["system"], []; self.thought = next((m.get("thinking", "") for m in reversed(self.messages) if m["role"] == "assistant"), "")
        for m in self.messages[-4:]: self.echo(m)
        ids = self.ids(); self.used = n = len(ids); keep = self.s.reusable(ids); wait = seconds_to_read(keep, n - keep)
        self.say(f"Opened {p.stem}: {len(self.messages)} messages, {n:,} tokens." + (f" Your next question reads them first, about {clock(wait)}." if wait > 2 else ""))
    def echo(self, m):
        if m["role"] == "user": con.print(Text.assemble(("\n❯ ", "bb"), m.get("shown") or m["content"][:400]))
        else: con.print(); con.print(md(m["content"]))
    def do_chats(self, _): [self.say(p.stem) for p in sorted(CHATS.glob("*.json"))] or self.say("No saved chats yet. Use /save name.")
    def do_stats(self, _):
        r, w, n, gb = self.s.read_stats, self.s.write_stats, self.used, lambda x: f"{x / 1e9:.1f} GB"; on, off = bar(n / LIMIT, 30); t = Table(box=None, show_header=False, padding=(0, 2)); row = lambda k, *v: t.add_row(Text(k, style="dim"), Text.assemble(*v))
        row("context", (on, "a"), (off, "grey30"), f"  {n:,} of {LIMIT:,} tokens ({100 * n / LIMIT:.1f}%)")
        if r: row("last reading", f"{r['read']:,} tokens in {clock(r['seconds'])}" + (f", {r['read'] / r['seconds']:,.0f} tok/s" if r["read"] > 500 else ""), (f"  {r['reused']:,} reused from the cache" if r["reused"] else "", "dim"))
        if w.get("seconds"): row("last answer", f"{w['tokens']:,} tokens, {w['tokens'] / w['seconds']:.0f} tok/s", (f"  {w['right']} of {w['guessed']} guesses right" if w["guessed"] else "", "dim"))
        row("GPU memory", f"{gb(self.mx.get_active_memory())} now, {gb(self.mx.get_peak_memory())} at most"); row("chips", "GPU only" if not self.s.use_ne else "GPU + Neural Engine" + ("" if self.s.ne else " (starts with the first long text)")); con.print(t)
    def do_clear(self, _): con.clear(); self.banner()
    def do_quit(self, _): return "quit"

    def run(self):
        self.banner(); [self.attach(f) for f in self.args.file]
        while True:
            con.print()
            try: line = self.prompt.prompt(HTML("<you>❯ </you>")).strip()
            except KeyboardInterrupt: self.say("Ctrl+D or /quit to leave."); continue
            except EOFError: break
            if not line: continue
            if line.startswith("/") and not pathlib.Path(line.split()[0]).exists():
                if self.command(line) == "quit": break
            else: self.ask(line)
        self.say("Bye.")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument("file", nargs="*", help="files to attach right away"); ap.add_argument("--system", help="system prompt")
    ap.add_argument("--no-think", action="store_true", help="answer without thinking first"); ap.add_argument("--gpu-only", action="store_true", help="don't use the Neural Engine"); Chat(ap.parse_args()).run()
