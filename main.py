"""train an n-gram on a text file and print a sample"""

import argparse

from ngram import END, NGram, join_sents, tokenize


def main(argv=None):
    p = argparse.ArgumentParser(description="train an n-gram on a text file and print a sample")
    p.add_argument("file")
    p.add_argument("-n", type=int, default=3)
    p.add_argument("-k", type=float, default=1.0)
    p.add_argument("--words", type=int, default=40)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--min-count", type=int, default=1)
    p.add_argument("--ppl", help="also score this file")
    p.add_argument("--next", help="print likely words after this phrase")
    p.add_argument("--temp", type=float, default=1.0, help="below 1 sticks to likely words, above 1 wanders")
    p.add_argument("--raw", action="store_true", help="sample from raw counts, skip the mix")
    args = p.parse_args(argv)

    with open(args.file, encoding="utf-8") as f:
        text = f.read()

    m = NGram(args.n)
    m.k = args.k
    nwords = m.train(text, min_count=args.min_count)
    print("trained on %d words vocab %d" % (nwords, len(m.vocab)))

    if args.ppl:
        with open(args.ppl, encoding="utf-8") as f:
            other = f.read()
        score = m.perplexity(other)
        if score == float("inf"):
            print("perplexity inf")
        else:
            print("perplexity %.3f" % score)

    if args.next is not None:
        ctx = tokenize(args.next)
        rows = m.next_words(ctx, limit=5)
        print("next:")
        if not rows:
            print("  (none)")
        for prob, w in rows:
            name = "<end>" if w == END else w
            print("  %-12s %.3f" % (name, prob))

    sents = m.generate_sents(args.words, seed=args.seed, smooth=not args.raw, temperature=args.temp)
    print(join_sents(sents))


if __name__ == "__main__":
    main()
