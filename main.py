"""train an n-gram on a text file and print a sample"""

import argparse

from ngram import NGram


def main(argv=None):
    p = argparse.ArgumentParser(description="train an n-gram on a text file and print a sample")
    p.add_argument("file")
    p.add_argument("-n", type=int, default=3)
    p.add_argument("-k", type=float, default=1.0)
    p.add_argument("--words", type=int, default=40)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--ppl", help="also score this file")
    args = p.parse_args(argv)

    with open(args.file, encoding="utf-8") as f:
        text = f.read()

    m = NGram(args.n)
    m.k = args.k
    nwords = m.train(text)
    print("trained on %d words vocab %d" % (nwords, len(m.vocab)))

    if args.ppl:
        with open(args.ppl, encoding="utf-8") as f:
            other = f.read()
        score = m.perplexity(other)
        if score == float("inf"):
            print("perplexity inf")
        else:
            print("perplexity %.3f" % score)

    sample = m.generate(args.words, seed=args.seed, keep_going=True)
    print(" ".join(sample))


if __name__ == "__main__":
    main()
