"""A conversation that stays in the cache, so every turn only reads what is new.

Global keys and values can simply be cut off at any token. The short convs and the
sliding layers can't, so their small state is saved at the end of every prompt.
Going back means cutting the first and restoring the second.
"""
import time
import numpy as np, mlx.core as mx
from .cache import FixedGlobalKVCache, RollbackSWACache, rollback_hybrid_cache
from .prompt import read_chunk
from .runtime import PromptLookupDrafter, _logits_all, make_hybrid_cache, patch_model
T = 2048

class Stopped(Exception): pass

class Sampler:
    """Temperature, top-k and a repetition penalty over the last `window` written tokens. Temperature 0 = always the best token."""
    def __init__(self, temp=0.1, top_k=50, penalty=1.1, window=64, seed=None): self.temp, self.top_k, self.penalty, self.window, self.rng = temp, top_k, penalty, window, np.random.default_rng(seed)
    @property
    def plain(self): return self.temp <= 0 and self.penalty == 1
    def pick(self, row, written):
        if self.penalty != 1 and written:
            i = np.array(list(set(written[-self.window:]))); v = row[i]; row[i] = np.where(v > 0, v / self.penalty, v * self.penalty)
        if self.temp <= 0: return int(row.argmax())
        k = min(self.top_k, len(row)) if self.top_k > 0 else len(row); top = np.argpartition(row, -k)[-k:]; p = (row[top] - row[top].max()) / self.temp
        p = np.exp(p); return int(self.rng.choice(top, p=p / p.sum()))

class Session:
    def __init__(self, lm, capacity=262144, neural_engine=True):
        self.lm, self.capacity, self.use_ne, self.ne = patch_model(lm), capacity, neural_engine, None
        self.cache = make_hybrid_cache(lm, capacity); self.tokens, self.saved, self.drafter, self.hidden = [], [], None, None
        self.read_stats, self.write_stats = {}, {}

    # going back
    def _save(self):
        s = []
        for c in self.cache:
            if isinstance(c, FixedGlobalKVCache): s.append(None)
            elif isinstance(c, RollbackSWACache): s.append((mx.contiguous(c.keys), mx.contiguous(c.values)))
            else: s.append((mx.contiguous(c[0]),))
        mx.eval([x for x in s if x], self.hidden); self.saved = [x for x in self.saved if x[0] < len(self.tokens)][-63:] + [(len(self.tokens), s, self.hidden)]

    def _go_back(self, n, states=None, hidden=None):
        for i, c in enumerate(self.cache):
            c.offset = n
            if isinstance(c, FixedGlobalKVCache): continue
            s = states[i] if states else None
            if isinstance(c, RollbackSWACache): c.keys, c.values = s or (None, None)
            else: c[0] = s[0] if s else None
        self.tokens, self.hidden = self.tokens[:n], hidden; self.saved = [x for x in self.saved if x[0] <= n]

    def reusable(self, ids):
        """How many tokens of this prompt are already in the cache."""
        p = next((i for i, (a, b) in enumerate(zip(self.tokens, ids)) if a != b), min(len(self.tokens), len(ids)))
        return p if p == len(self.tokens) < len(ids) else max((x[0] for x in self.saved if x[0] <= p), default=0)

    # reading
    def read(self, ids, progress=None, stop=lambda: False):
        """Bring the cache to exactly `ids`. progress(done, total) runs after every chunk. Raises Stopped, keeping what was read."""
        keep, t = self.reusable(ids), time.perf_counter()
        if keep != len(self.tokens): self._go_back(*next((x for x in self.saved if x[0] == keep), (0,)))
        on_ne, new = False, len(ids) - keep
        while len(self.tokens) < len(ids):
            at = len(self.tokens); x = ids[at:at + T]; ne = self.use_ne and len(x) == T and at >= 256
            if ne and self.ne is None:
                from .ne.split import SplitReader
                self.ne = SplitReader(self.lm)
            if ne and not on_ne: self.ne.load_state(self.cache)
            if on_ne and not ne: self.ne.store_state(self.cache, at)
            on_ne = ne; a = mx.array(x, dtype=mx.int32)[None]
            self.hidden = self.ne.read_chunk(a, self.cache) if ne else read_chunk(self.lm, a, self.cache)
            mx.eval(self.hidden, [c.state for c in self.cache]); self.tokens = self.tokens + x
            if progress: progress(len(self.tokens) - keep, new)
            if stop() and len(self.tokens) < len(ids): break
        if on_ne: self.ne.store_state(self.cache, len(self.tokens)); mx.eval([c.state for c in self.cache])
        if new: self._save()
        s = time.perf_counter() - t; self.read_stats = {"reused": keep, "read": len(self.tokens) - keep, "seconds": s}
        if len(self.tokens) < len(ids): raise Stopped

    # writing
    def write(self, max_new, sampler, eos, guess=True, stop=lambda: False):
        """Yields lists of new tokens. The cache always holds everything except the newest token."""
        rows = lambda logits: np.array(logits.astype(mx.float32))
        max_new = min(max_new, self.capacity - len(self.tokens) - 8); written, t = [], time.perf_counter()
        st = self.write_stats = {"tokens": 0, "seconds": 0.0, "guessed": 0, "right": 0}
        def choose(logits):                                            # logits: rows x vocab -> a function that picks row i
            if sampler.plain: best = mx.argmax(logits, -1).tolist(); return lambda i: best[i]
            r = rows(logits); return lambda i: sampler.pick(r[i], written)
        if max_new < 1: return
        cur = choose(self.lm.model.embed_tokens.as_linear(self.hidden)[0])(0)
        written.append(cur); st["tokens"] = 1; yield [cur]
        if guess:
            d = self.drafter; now = self.tokens + [cur]
            if d is not None and d.tokens == now[:len(d.tokens)]: d.extend(now[len(d.tokens):])
            else: self.drafter = PromptLookupDrafter(now)
        else: self.drafter = None
        # Checking 8 tokens costs 1.2 times one token in an empty cache and 1.9 times in a full one.
        # If the last guesses didn't earn that back, only try again every 16 tokens.
        gain, rest = 1.0, 0
        while cur not in eos and len(written) < max_new and not stop():
            worth = gain > 0.25 + 0.75 * len(self.tokens) / 262144 or rest >= 16
            draft = (self.drafter.propose() if guess and worth else [])[:max_new - len(written) - 1]; draft = draft if len(draft) >= 2 else []
            at = len(self.tokens); seq = [cur] + draft; pick = choose(_logits_all(self.lm, mx.array([seq], dtype=mx.int32), self.cache)[0]); new = []
            for i in range(len(seq)):
                new.append(pick(i)); written.append(new[-1])
                if new[-1] in eos or i == len(draft) or new[-1] != draft[i]: break
            used = len(new)                                            # tokens of seq that really belong to the text
            if used < len(seq): rollback_hybrid_cache(self.cache, prev_offset=at, n_accepted=used)
            self.tokens += seq[:used]; cur = new[-1]
            if guess: self.drafter.extend(new)
            if draft: gain, rest = (0.75 * gain + 0.25 * (used - 1), 0)
            else: rest += 1
            st["guessed"] += len(draft); st["right"] += used - 1; st["tokens"] = len(written); st["seconds"] = time.perf_counter() - t; yield new
