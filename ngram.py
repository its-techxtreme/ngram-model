import re
from collections import defaultdict

# keep letters numbers and apostrophes, junk the rest
_word = re.compile(r"[a-z0-9']+")

START = "<s>"
END = "</s>"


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
        self.counts = defaultdict(lambda: defaultdict(int))
        self.ctx_tot = defaultdict(int)

    def train(self, text):
        toks = tokenize(text)
        self.train_tokens(toks)
        return len(toks)

    def train_tokens(self, toks):
        if self.n == 1:
            padded = list(toks) + [END]
        else:
            padded = [START] * (self.n - 1) + list(toks) + [END]
        span = self.n - 1
        for i in range(span, len(padded)):
            ctx = tuple(padded[i - span:i])
            w = padded[i]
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

    def prob(self, word, context):
        # plain mle. unseen stuff is 0 and thats a problem for later
        ctx = self._ctx(context)
        tot = self.ctx_tot.get(ctx, 0)
        if tot == 0:
            return 0.0
        bag = self.counts.get(ctx)
        c = 0 if bag is None else bag.get(word, 0)
        return c / tot
