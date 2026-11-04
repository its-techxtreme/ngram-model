import math
import random
import re
from collections import defaultdict

# keep letters numbers and apostrophes, junk the rest
_word = re.compile(r"[a-z0-9']+")
# split after a letter so 3.14 stays one sentence. newlines count too
_break = re.compile(r"(?<=[A-Za-z])[.!?]+|\n+")

START = "<s>"
END = "</s>"
UNK = "<unk>"


def tokenize(text):
    if not isinstance(text, str):
        raise TypeError("text has to be a string")
    return _word.findall(text.lower())


class NGram:
    def __init__(self, n=2):
        # bool is an int and we dont want n=True sneaking in
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise ValueError("n has to be an int >= 1")
        self.n = n
        self.k = 1.0
        self.vocab = set()
        self.counts = defaultdict(lambda: defaultdict(int))
        self.ctx_tot = defaultdict(int)

    def train(self, text, min_count=1):
        if not isinstance(text, str):
            raise TypeError("text has to be a string")
        if isinstance(min_count, bool) or not isinstance(min_count, int) or min_count < 1:
            raise ValueError("min_count has to be an int >= 1")
        parts = []
        for part in _break.split(text):
            toks = tokenize(part)
            if toks:
                parts.append(toks)
        # one-off words become unk so the bucket actually has a count
        if min_count > 1 and parts:
            freq = defaultdict(int)
            for toks in parts:
                for t in toks:
                    freq[t] += 1
            parts = [[t if freq[t] >= min_count else UNK for t in toks] for toks in parts]
        if not parts:
            self.train_tokens([])
            return 0
        n = 0
        for toks in parts:
            self.train_tokens(toks)
            n += len(toks)
        return n

    def train_tokens(self, toks):
        if self.n == 1:
            padded = list(toks) + [END]
        else:
            padded = [START] * (self.n - 1) + list(toks) + [END]
        for t in toks:
            self.vocab.add(t)
        # every suffix of the context too, so a miss can fall back to a shorter n
        span = self.n - 1
        for i in range(span, len(padded)):
            w = padded[i]
            full = padded[i - span:i]
            for size in range(0, self.n):
                ctx = tuple(full[len(full) - size:])
                self.counts[ctx][w] += 1
                self.ctx_tot[ctx] += 1

    def count(self, context, word):
        ctx = tuple(context)
        bag = self.counts.get(ctx)
        if not bag:
            return 0
        return bag.get(word, 0)

    def _ctx(self, context):
        if context is None:
            context = ()
        if self.n == 1:
            return ()
        ctx = tuple(context)
        need = self.n - 1
        if len(ctx) < need:
            ctx = (START,) * (need - len(ctx)) + ctx
        elif len(ctx) > need:
            ctx = ctx[-need:]
        return ctx

    def prob(self, word, context, k=None):
        # add-k. k=0 is the old mle which goes to 0 way too fast
        if k is None:
            k = self.k
        if isinstance(k, bool) or not isinstance(k, (int, float)) or k < 0:
            raise ValueError("k cant be negative")
        ctx = self._ctx(context)
        if word != END and word != UNK and word not in self.vocab:
            word = UNK
        tot = self.ctx_tot.get(ctx, 0)
        bag = self.counts.get(ctx)
        c = 0 if bag is None else bag.get(word, 0)
        # end and unk once each, even if unk showed up as a real token
        V = len(self.vocab | {END, UNK})
        if k == 0:
            if tot == 0:
                return 0.0
            return c / tot
        return (c + k) / (tot + k * V)

    def _sample(self, ctx, rng):
        c = tuple(ctx)
        while True:
            bag = self.counts.get(c)
            tot = self.ctx_tot.get(c, 0)
            if bag and tot:
                words = list(bag.keys())
                weights = [bag[w] for w in words]
                return rng.choices(words, weights=weights, k=1)[0]
            if len(c) == 0:
                return None
            c = c[1:]

    def generate(self, n_words=20, seed=None, context=None, keep_going=False):
        if isinstance(n_words, bool) or not isinstance(n_words, int) or n_words < 0:
            raise ValueError("n_words has to be an int >= 0")
        rng = random.Random(seed)
        if context is None:
            ctx = [START] * (self.n - 1)
        else:
            ctx = list(self._ctx(context))
        out = []
        blanks = 0
        while len(out) < n_words:
            pick = self._sample(ctx, rng)
            if pick is None:
                break
            if pick == END:
                if not keep_going:
                    break
                blanks += 1
                # a few empty draws in a row means the model has nothing else to say
                if blanks > 4:
                    break
                ctx = [START] * (self.n - 1)
                continue
            blanks = 0
            out.append(pick)
            ctx.append(pick)
            if self.n > 1:
                ctx = ctx[-(self.n - 1):]
        return out

    def perplexity(self, text, k=None):
        if not isinstance(text, str):
            raise TypeError("text has to be a string")
        if k is None:
            k = self.k
        # same check prob() does, so a bad k fails before we divide
        if isinstance(k, bool) or not isinstance(k, (int, float)) or k < 0:
            raise ValueError("k cant be negative")
        logp = 0.0
        seen = 0
        for part in _break.split(text):
            toks = tokenize(part)
            if not toks:
                continue
            if self.n == 1:
                padded = toks + [END]
            else:
                padded = [START] * (self.n - 1) + toks + [END]
            span = self.n - 1
            for i in range(span, len(padded)):
                p = self.prob(padded[i], tuple(padded[i - span:i]), k=k)
                if p <= 0.0:
                    return float("inf")
                logp += math.log(p)
                seen += 1
        if seen == 0:
            return float("inf")
        return math.exp(-logp / seen)
