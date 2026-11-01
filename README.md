# N-gram model

Counts word sequences and can ramble in the same style. This is the language model part of the assignment.

## Run

```
python main.py notes.txt -n 3 --words 40 --seed 2
```

`--ppl some.txt` scores that file after training. `-k 0` turns smoothing off. `-n` is the order, so 2 is bigrams and 3 is trigrams.

`notes.txt` is just a short paragraph so the command has something to chew on. Swap in your own text file.

## Files

- `ngram.py` the model
- `main.py` reads a file and prints a sample
- `test_ngram.py` the checks
- `notes.txt` sample corpus

## How it behaves

Unseen words share an `<unk>` bucket. Add-k (default k = 1) keeps a brand new word from getting probability 0, which is what made perplexity explode before.

Generation samples from the raw counts, not from the smoothed distribution. If it sampled with add-k it would keep drawing unk. When a context never showed up it backs off to a shorter one.

A period, question mark, exclamation mark, or a newline starts a new sentence. `3.14` stays together because the character before the dot is a digit.

By default `generate` stops at the end of a sentence. The command line passes `keep_going` so `--words` actually gets that many words.

## Tests

```
python -m unittest
```

No extra packages. Python 3.11 is what I ran it on.
