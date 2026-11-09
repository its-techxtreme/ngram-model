# N-gram model

A small word-level language model. It learns which words tend to follow which, then it can score a new sentence or write a few of its own.

Trained on `notes.txt` with seed 2, it prints something like:

> maya had the notes again. i missed the first bus and the rain had stopped. i copied the notes. the bus was late and the rain started before.

## Quick start

From this folder:

```bash
python main.py notes.txt -n 3 --words 28 --seed 2
```

Score a file and see what the model expects next:

```bash
python main.py notes.txt -n 3 --words 28 --seed 2 --ppl notes.txt --next "the notes"
```

```text
trained on 157 words vocab 72
perplexity 31.005
next:
  the          0.043
  <end>        0.031
  on           0.024
  again        0.023
  from         0.023
maya had the notes again. i missed the first bus and the rain had stopped. i copied the notes. the bus was late and the rain started before.
```

That perplexity is on the same file it just trained on, so it is the optimistic number. On a held-out paragraph the mixed model scored about 42, and the old single-order score was about 51.

`notes.txt` is only there so the command has something to read. Pass any utf-8 text file instead.

## Options

| Flag | Default | What it does |
| --- | --- | --- |
| `file` | | Text to train on |
| `-n` | `3` | Order. `2` is bigrams, `3` is trigrams |
| `-k` | `1` | Add-k smoothing. `0` turns it off |
| `--words` | `40` | How many words to generate |
| `--seed` | random | Same seed, same sample |
| `--min-count` | `1` | Words rarer than this become `<unk>` |
| `--ppl FILE` | | Perplexity of that file after training |
| `--next TEXT` | | Five most likely words after the phrase |
| `--raw` | off | Sample from raw counts and ignore the mix |

## From Python

```python
from ngram import NGram

m = NGram(3)
m.train(open("notes.txt", encoding="utf-8").read())

print(m.perplexity("the bus was late."))
print(m.next_words(["the", "bus"], limit=3))
print(m.generate_sents(12, seed=1, smooth=True))
```

`prob(word, context)` is add-k at the full order only. `mix(word, context)` blends the shorter orders in. Perplexity uses `mix` unless you pass `interpolated=False`.

`generate(...)` returns one flat list of words and stops at the end of a sentence, unless `keep_going=True`. `generate_sents(...)` returns a list of sentences and stops once it has enough words. `join_sents` turns that into a string with periods.

## How the pieces fit

**Tokens.** Text is lowercased. A token is letters, digits, or an apostrophe, so `Don't` stays one word and `well-known` becomes two. `<s>` is the start of a sentence and `</s>` is the end. You normally never type those.

**Sentences.** A period, question mark, exclamation mark, or newline starts a new sentence, so `sat. the` does not become a real pair. `3.14` stays one sentence because the character before the dot is a digit. `Dr. Smith` still splits. That case is not handled.

**Counts.** For a trigram the model stores the trigram and the shorter bigram and unigram underneath it. That is what makes backoff and the mix possible.

**Add-k.** A word that never followed this context used to get probability 0, and perplexity went to infinity. Add-k gives every known word, `</s>`, and `<unk>` a little count. Anything outside the vocab is read as `<unk>`.

**Mix.** The probability is a weighted sum of the unigram, the bigram, and so on up to `n`. Longer context gets a larger weight. For `n=3` the weights are 1/6, 2/6, and 3/6. `set_weights` replaces them. They have to be non-negative and sum to 1.

**Rare words.** `--min-count 2` (or `train(text, min_count=2)`) rewrites words that appear once as `<unk>`, so the unknown bucket has a real count instead of only a smoothing leftover.

**Generation.** The sampler stays on a context that was actually seen, backing off to a shorter one if needed. If several words are possible it weights them with the mix (`k=0`), so a tie leans toward the word that is also common on its own. `--raw` skips that and uses the counts alone. `<unk>` is not written out.

## Tests

```bash
python -m unittest
```

No extra packages. This was run on Python 3.11.

## Files

| File | Role |
| --- | --- |
| `ngram.py` | Model |
| `main.py` | Command line |
| `test_ngram.py` | Checks |
| `notes.txt` | Short sample corpus |
