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


def join_sents(sents):
    bits = []
    for s in sents:
        if not s:
            continue
        words = list(s)
        words[0] = words[0][:1].upper() + words[0][1:]
        bits.append(" ".join(words))
    if not bits:
        return ""
    return ". ".join(bits) + "."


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
        self._w = None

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

    def _check_k(self, k):
        if k is None:
            k = self.k
        if isinstance(k, bool) or not isinstance(k, (int, float)) or k < 0:
            raise ValueError("k cant be negative")
        return k

    def _order_prob(self, word, ctx, k):
        ctx = tuple(ctx)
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

    def prob(self, word, context, k=None):
        # add-k at the full order only. k=0 is the old mle
        k = self._check_k(k)
        return self._order_prob(word, self._ctx(context), k)

    def weights(self):
        if self._w is not None:
            return list(self._w)
        # longer context gets more say. n=2 is 1/3 unigram and 2/3 bigram
        raw = [i + 1 for i in range(self.n)]
        s = float(sum(raw))
        return [x / s for x in raw]

    def set_weights(self, ws):
        ws = list(ws)
        if len(ws) != self.n:
            raise ValueError("need %d weights for this n" % self.n)
        total = 0.0
        for w in ws:
            if isinstance(w, bool) or not isinstance(w, (int, float)) or w < 0:
                raise ValueError("weights have to be >= 0")
            total += float(w)
        if abs(total - 1.0) > 1e-6:
            raise ValueError("weights have to sum to 1")
        self._w = [float(w) for w in ws]

    def mix(self, word, context, k=None):
        # blend every order so a missed trigram can still use the bigram
        k = self._check_k(k)
        ctx = self._ctx(context)
        lam = self.weights()
        got = 0.0
        for i, w in enumerate(lam):
            if i == 0:
                c = ()
            else:
                c = ctx[-i:]
            got += w * self._order_prob(word, c, k)
        return got

    def next_words(self, context=None, limit=5, k=None):
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("limit has to be an int >= 1")
        words = [w for w in self.vocab if w != UNK]
        words.append(END)
        rows = [(self.mix(w, context, k=k), w) for w in words]
        rows.sort(key=lambda t: (-t[0], t[1]))
        return rows[:limit]

    def _check_temp(self, temperature):
        if temperature is None:
            temperature = 1.0
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or temperature <= 0:
            raise ValueError("temperature has to be > 0")
        return float(temperature)

    def _apply_temp(self, weights, temperature):
        # 1 has to stay exact or the old seeds would drift
        if temperature == 1.0:
            return weights
        return [float(w) ** (1.0 / temperature) for w in weights]

    def _sample(self, ctx, rng, temperature=1.0):
        c = tuple(ctx)
        while True:
            bag = self.counts.get(c)
            tot = self.ctx_tot.get(c, 0)
            if bag and tot:
                words = list(bag.keys())
                weights = self._apply_temp([bag[w] for w in words], temperature)
                return rng.choices(words, weights=weights, k=1)[0]
            if len(c) == 0:
                return None
            c = c[1:]

    def _sample_mix(self, ctx, rng, temperature=1.0):
        # stay on a context we actually counted, but break ties with the mix
        c = tuple(ctx)
        bag = None
        while True:
            found = self.counts.get(c)
            if found and self.ctx_tot.get(c, 0):
                bag = found
                break
            if len(c) == 0:
                return None
            c = c[1:]
        words = [w for w in bag.keys() if w != UNK]
        if not words:
            return None
        weights = [self.mix(w, ctx, k=0) for w in words]
        if sum(weights) <= 0:
            weights = [bag[w] for w in words]
        weights = self._apply_temp(weights, temperature)
        return rng.choices(words, weights=weights, k=1)[0]

    def _draw(self, ctx, rng, smooth, temperature=1.0):
        if smooth:
            return self._sample_mix(ctx, rng, temperature)
        return self._sample(ctx, rng, temperature)

    def generate(self, n_words=20, seed=None, context=None, keep_going=False, smooth=False, temperature=1.0):
        if isinstance(n_words, bool) or not isinstance(n_words, int) or n_words < 0:
            raise ValueError("n_words has to be an int >= 0")
        temperature = self._check_temp(temperature)
        rng = random.Random(seed)
        if context is None:
            ctx = [START] * (self.n - 1)
        else:
            ctx = list(self._ctx(context))
        out = []
        blanks = 0
        while len(out) < n_words:
            pick = self._draw(ctx, rng, smooth, temperature)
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

    def generate_sents(self, n_words=20, seed=None, smooth=False, max_sents=12, temperature=1.0):
        if isinstance(n_words, bool) or not isinstance(n_words, int) or n_words < 0:
            raise ValueError("n_words has to be an int >= 0")
        temperature = self._check_temp(temperature)
        rng = random.Random(seed)
        sents = []
        got = 0
        stalls = 0
        while got < n_words and len(sents) < max_sents:
            ctx = [START] * (self.n - 1)
            cur = []
            while got + len(cur) < n_words:
                pick = self._draw(ctx, rng, smooth, temperature)
                if pick is None or pick == END:
                    break
                cur.append(pick)
                ctx.append(pick)
                if self.n > 1:
                    ctx = ctx[-(self.n - 1):]
            if not cur:
                stalls += 1
                if stalls > 4:
                    break
                continue
            stalls = 0
            sents.append(cur)
            got += len(cur)
        return sents

    def perplexity(self, text, k=None, interpolated=True):
        if not isinstance(text, str):
            raise TypeError("text has to be a string")
        k = self._check_k(k)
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
                ctx = tuple(padded[i - span:i])
                if interpolated:
                    p = self.mix(padded[i], ctx, k=k)
                else:
                    p = self.prob(padded[i], ctx, k=k)
                if p <= 0.0:
                    return float("inf")
                logp += math.log(p)
                seen += 1
        if seen == 0:
            return float("inf")
        return math.exp(-logp / seen)
