# N-gram model

This is a small language model that learns which words tend to follow which. After it has read some text, it can guess the next word, score a new sentence, or write a few sentences of its own.

It is a college project by **Atharva Chavan** and **Abhrajit Gogoi** ([Abhrajit-Gogoi](https://github.com/Abhrajit-Gogoi)).

## What an n-gram is

An n-gram is just a short run of words.

- `n = 1` is a unigram. The model only knows how often each word appears.
- `n = 2` is a bigram. It knows which word followed which.
- `n = 3` is a trigram. It looks at the previous two words before guessing.

Take this tiny text:

```text
the cat sat. the cat ran.
```

A bigram model walks the first sentence like this:

| Previous word | Next word |
| --- | --- |
| (start) | the |
| the | cat |
| cat | sat |
| sat | (end) |

The second sentence does the same thing on its own. `sat` is not trained as a lead-in to `the`, because the period split them.

In that text, `the` is followed by `cat` both times and never by `ran`. With raw counts the chance of `cat` after `the` is 1, and the chance of `ran` is 0. The mixed probability (the one the model actually uses for scoring) pulls those toward the unigram, so a word the model has seen somewhere else is not impossible:

| Word after `the` | Times it happened | Raw chance | Mixed chance |
| --- | --- | --- | --- |
| cat | 2 | 1.00 | 0.75 |
| ran | 0 | 0.00 | 0.042 |

`ran` is not zero in the mix because one third of a bigram mix is the unigram, and `ran` does show up in the text. The other two thirds still come from the bigram, which is why `cat` stays far ahead.

## Quick start

From this folder:

```bash
python main.py notes.txt -n 3 --words 28 --seed 2 --temp 0.7
```

To also score the file and see the five most likely words after a phrase:

```bash
python main.py notes.txt -n 3 --words 28 --seed 2 --temp 0.7 --ppl notes.txt --next "the notes"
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
I stood the whole way and read the notes the next morning from maya. Maya had the notes from the morning lecture. The notes in the lab ran.
```

`notes.txt` is only a short sample so the command has something to read. Any utf-8 text file works in its place.

`<end>` in the ranking means the model wants to stop the sentence there.

## How to read the numbers

**Perplexity** is how surprised the model is, on average, at each next word.

- Lower is better.
- 1 would mean it predicted every word with total confidence.
- A bigger number means it was guessing.

The `31.005` above is the training file scored against itself, so it is the flattering number. New text scores worse. On the last paragraph of `notes.txt`, after training on the rest, the mixed model landed around 42. The older version, which used only the full n-gram, landed around 51.

If you turn smoothing off with `-k 0` and the new text has a word the model has never seen, perplexity becomes `inf`. The model assigned that word a chance of 0, and you cannot be more surprised than that.

**Temperature** only affects the writing, not the score.

| `--temp` | What the sample does |
| --- | --- |
| `0.7` | Stays closer to the likely words. This is the sample above |
| `1` | Default. Uses the probabilities as they are |
| `1.8` | More willing to pick a less likely word |

Same seed and a different temperature give a different paragraph.

## Options

| Flag | Default | What it does |
| --- | --- | --- |
| `file` | | Text to train on |
| `-n` | `3` | Order. `2` is bigrams, `3` is trigrams |
| `-k` | `1` | Add-k smoothing. `0` turns it off |
| `--words` | `40` | How many words to generate |
| `--seed` | random | Same seed, same sample |
| `--temp` | `1` | Lower sticks to likely words. Higher wanders |
| `--min-count` | `1` | Words rarer than this become `<unk>` |
| `--ppl FILE` | | Perplexity of that file after training |
| `--next TEXT` | | Five most likely words after the phrase |
| `--raw` | off | Sample from the raw counts and skip the mix |

## From Python

```python
from ngram import NGram, join_sents

m = NGram(3)
m.train(open("notes.txt", encoding="utf-8").read())

# how surprised the model is by this sentence
print(m.perplexity("the bus was late."))

# best guesses for the word after "the bus"
print(m.next_words(["the", "bus"], limit=3))

# a few sentences, then a normal looking string
sents = m.generate_sents(12, seed=1, smooth=True, temperature=0.7)
print(join_sents(sents))
```

A few names that are easy to mix up:

| Call | What you get |
| --- | --- |
| `prob(word, context)` | Add-k at the full order only. `k=0` is the raw count divided by the total |
| `mix(word, context)` | The blended probability. This is what perplexity uses |
| `perplexity(text)` | One number for the whole text. Pass `interpolated=False` to score with `prob` instead |
| `generate(...)` | A flat list of words. Stops at the end of a sentence unless `keep_going=True` |
| `generate_sents(...)` | A list of sentences, stopping once it has written enough words |
| `join_sents(sents)` | Those sentences as one string, with a capital letter and a period |

`set_weights` replaces the blend. For a trigram the default is 1/6 unigram, 2/6 bigram, 3/6 trigram. The numbers have to be zero or more and they have to add up to 1.

## How it is built

**Tokens.** Everything is lowercased. A word is letters, digits, or an apostrophe, so `Don't` stays one token and `well-known` becomes two. The model adds `<s>` at the start of a sentence and `</s>` at the end. You do not type those yourself.

**Sentences.** A period, question mark, exclamation mark, or a newline starts a new sentence. `3.14` stays together because the character before the dot is a digit. `Dr. Smith` still gets split. That case is not handled.

**Counts.** A trigram model also stores the bigram and the unigram underneath it. That is what lets it fall back when it has never seen the full three-word context.

**Add-k.** A word that never followed this context used to get probability 0, and the score blew up. Add-k pretends every known word, plus `</s>` and `<unk>`, was seen `k` extra times. A word that is not in the vocab is read as `<unk>`.

**Rare words.** `train(text, min_count=2)` or `--min-count 2` rewrites words that show up once as `<unk>`. Then the unknown bucket has a real count, instead of only the smoothing leftover.

**Writing.** The sampler stays on a context that was actually counted, and backs off to a shorter one if that context is missing. When several next words are possible, it weights them with the mix. `--raw` skips the mix and uses the counts alone. `<unk>` is never printed. Temperature reshapes those weights before the draw. `join_sents` then capitalizes the first word of each sentence.

## What this is not

It is not a neural network, and it has no memory past the last `n - 1` words. On a short file it will repeat phrases from the training text. That is the model working, not a bug. Give it more text and the repetitions thin out.

## Tests

```bash
python -m unittest
```

No extra packages. This was run on Python 3.11.

## Files

| File | Role |
| --- | --- |
| `ngram.py` | The model |
| `main.py` | The command line |
| `test_ngram.py` | The checks |
| `notes.txt` | A short sample to train on |
