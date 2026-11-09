import unittest

from ngram import END, START, UNK, NGram, join_sents, tokenize


class TestTokenize(unittest.TestCase):
    def test_lower(self):
        self.assertEqual(tokenize("Hello WORLD"), ["hello", "world"])

    def test_punct_and_space(self):
        self.assertEqual(tokenize("wait,  what?\nno."), ["wait", "what", "no"])

    def test_empty(self):
        self.assertEqual(tokenize(""), [])
        self.assertEqual(tokenize("   ... ---"), [])

    def test_apostrophe_and_digits(self):
        self.assertEqual(tokenize("Don't stop at room 12b"), ["don't", "stop", "at", "room", "12b"])

    def test_hyphen_splits(self):
        self.assertEqual(tokenize("well-known path"), ["well", "known", "path"])

    def test_not_a_string(self):
        with self.assertRaises(TypeError):
            tokenize(None)
        with self.assertRaises(TypeError):
            tokenize(["hello"])


class TestCounts(unittest.TestCase):
    def test_unigram(self):
        m = NGram(1)
        self.assertEqual(m.train("a b a"), 3)
        self.assertEqual(m.count((), "a"), 2)
        self.assertEqual(m.count((), "b"), 1)
        self.assertEqual(m.count((), END), 1)
        self.assertEqual(m.ctx_tot[()], 4)

    def test_bigram(self):
        m = NGram(2)
        m.train("the cat sat")
        self.assertEqual(m.count((START,), "the"), 1)
        self.assertEqual(m.count(("the",), "cat"), 1)
        self.assertEqual(m.count(("cat",), "sat"), 1)
        self.assertEqual(m.count(("sat",), END), 1)
        self.assertEqual(m.count(("the",), "sat"), 0)

    def test_trigram(self):
        m = NGram(3)
        m.train("the cat sat on")
        self.assertEqual(m.count((START, START), "the"), 1)
        self.assertEqual(m.count((START, "the"), "cat"), 1)
        self.assertEqual(m.count(("the", "cat"), "sat"), 1)
        self.assertEqual(m.count(("cat", "sat"), "on"), 1)
        self.assertEqual(m.count(("sat", "on"), END), 1)

    def test_train_adds_up(self):
        m = NGram(2)
        m.train("the cat")
        m.train("the dog")
        self.assertEqual(m.count((START,), "the"), 2)
        self.assertEqual(m.count(("the",), "cat"), 1)
        self.assertEqual(m.count(("the",), "dog"), 1)

    def test_empty_text(self):
        m = NGram(2)
        self.assertEqual(m.train("   ..."), 0)
        # still close the empty sentence
        self.assertEqual(m.count((START,), END), 1)

    def test_bad_n(self):
        with self.assertRaises(ValueError):
            NGram(0)
        with self.assertRaises(ValueError):
            NGram(-3)
        with self.assertRaises(ValueError):
            NGram(1.5)
        with self.assertRaises(ValueError):
            NGram(True)

    def test_missing_context_is_zero(self):
        m = NGram(2)
        m.train("hi")
        self.assertEqual(m.count(("nope",), "hi"), 0)
        # peeking at a missing context should not invent a bucket
        self.assertNotIn(("nope",), m.counts)


class TestProb(unittest.TestCase):
    def _mass(self, m, ctx):
        words = list(m.vocab) + [END, UNK]
        return sum(m.prob(w, ctx) for w in words)

    def test_k0_matches_old_mle(self):
        m = NGram(2)
        m.train("the cat sat")
        m.train("the cat ran")
        self.assertAlmostEqual(m.prob("cat", ("the",), k=0), 1.0)
        self.assertAlmostEqual(m.prob("sat", ("cat",), k=0), 0.5)
        self.assertAlmostEqual(m.prob("ran", ("cat",), k=0), 0.5)
        self.assertEqual(m.prob("dog", ("the",), k=0), 0.0)
        self.assertEqual(m.prob("cat", ("zzz",), k=0), 0.0)

    def test_add_one_moves_mass_off_zero(self):
        m = NGram(2)
        m.train("the cat sat")
        m.train("the cat ran")
        # vocab the/cat/sat/ran plus end plus unk = 6
        # "the" only ever continues as cat, count 2
        self.assertAlmostEqual(m.prob("cat", ("the",)), (2 + 1) / (2 + 6))
        # dog was never seen so it falls into unk, and unk was never counted
        self.assertAlmostEqual(m.prob("dog", ("the",)), (0 + 1) / (2 + 6))
        self.assertGreater(m.prob("dog", ("the",)), 0.0)
        self.assertAlmostEqual(m.prob("dog", ("the",)), m.prob(UNK, ("the",)))

    def test_unseen_context_still_sums_to_one(self):
        m = NGram(2)
        m.train("the cat")
        self.assertAlmostEqual(self._mass(m, ("dog",)), 1.0)
        self.assertGreater(m.prob("cat", ("dog",)), 0.0)

    def test_unigram_probs(self):
        m = NGram(1)
        m.train("a b a")
        # events a,a,b,end = 4. vocab a,b plus end unk = 4
        self.assertAlmostEqual(m.prob("a", ()), (2 + 1) / (4 + 4))
        self.assertAlmostEqual(m.prob("b", ("ignored",)), (1 + 1) / (4 + 4))
        self.assertAlmostEqual(m.prob(END, ()), (1 + 1) / (4 + 4))

    def test_every_context_sums_to_one(self):
        m = NGram(3)
        m.k = 0.5
        m.train("the cat sat on the mat")
        for ctx in [(), ("the", "cat"), ("nope", "nope"), ("mat",)]:
            self.assertAlmostEqual(self._mass(m, ctx), 1.0)

    def test_long_context_gets_trimmed(self):
        m = NGram(2)
        m.train("the cat")
        # same context as just ("the",)
        self.assertAlmostEqual(m.prob("cat", ("xx", "the")), m.prob("cat", ("the",)))

    def test_short_context_pads_with_start(self):
        m = NGram(3)
        m.train("hi there")
        self.assertAlmostEqual(m.prob("hi", ()), m.prob("hi", (START, START)))

    def test_bad_k(self):
        m = NGram(1)
        m.train("hi")
        with self.assertRaises(ValueError):
            m.prob("hi", (), k=-0.1)
        with self.assertRaises(ValueError):
            m.prob("hi", (), k=True)

    def test_untrained_still_sums(self):
        m = NGram(4)
        # no vocab yet so the only outcomes are end and unk
        self.assertAlmostEqual(m.prob(END, ()) + m.prob(UNK, ()), 1.0)
        self.assertAlmostEqual(m.prob("nope", ()), m.prob(UNK, ()))


class TestGenerate(unittest.TestCase):
    def test_untrained(self):
        m = NGram(2)
        self.assertEqual(m.generate(10, seed=1), [])

    def test_zero_words(self):
        m = NGram(2)
        m.train("hello there")
        self.assertEqual(m.generate(0, seed=1), [])

    def test_one_legal_path(self):
        m = NGram(2)
        m.train("alpha beta gamma")
        self.assertEqual(m.generate(10, seed=0), ["alpha", "beta", "gamma"])
        # past the end token it just starts the only sentence again
        again = m.generate(7, seed=0, keep_going=True)
        self.assertEqual(again, ["alpha", "beta", "gamma", "alpha", "beta", "gamma", "alpha"])
        # sentence helper keeps going until the word budget, same path
        self.assertEqual(
            m.generate_sents(10, seed=0),
            [
                ["alpha", "beta", "gamma"],
                ["alpha", "beta", "gamma"],
                ["alpha", "beta", "gamma"],
                ["alpha"],
            ],
        )

    def test_smooth_stays_in_vocab(self):
        m = NGram(3)
        m.train("the cat sat on the mat. the cat ran to the mat. the dog sat on the mat.")
        a = m.generate(16, seed=9, keep_going=True, smooth=True)
        b = m.generate(16, seed=9, keep_going=True, smooth=True)
        self.assertEqual(a, b)
        self.assertEqual(len(a), 16)
        for w in a:
            self.assertIn(w, m.vocab)
            self.assertNotEqual(w, UNK)

    def test_smooth_prefers_the_common_word(self):
        m = NGram(2)
        # x and y follow "a" once each, but y is all over the rest
        m.train("a x. a y. " + " ".join(["y."] * 12))
        self.assertEqual(m.count(("a",), "x"), 1)
        self.assertEqual(m.count(("a",), "y"), 1)
        raw = 0
        sm = 0
        for s in range(100):
            if m.generate(1, seed=s, context=("a",), smooth=False) == ["y"]:
                raw += 1
            if m.generate(1, seed=s, context=("a",), smooth=True) == ["y"]:
                sm += 1
        self.assertGreater(sm, raw)

    def test_low_temperature_sticks(self):
        m = NGram(2)
        m.train("a x. a y. " + " ".join(["y."] * 12))
        warm = 0
        cold = 0
        for s in range(80):
            if m.generate(1, seed=s, context=("a",), smooth=True, temperature=1) == ["y"]:
                warm += 1
            if m.generate(1, seed=s, context=("a",), smooth=True, temperature=0.3) == ["y"]:
                cold += 1
        self.assertGreater(cold, warm)

    def test_bad_temperature(self):
        m = NGram(1)
        m.train("hi")
        with self.assertRaises(ValueError):
            m.generate(3, temperature=0)
        with self.assertRaises(ValueError):
            m.generate(3, temperature=-1)
        with self.assertRaises(ValueError):
            m.generate_sents(3, temperature=True)

    def test_join_sents(self):
        self.assertEqual(join_sents([["the", "cat"], ["sat"]]), "The cat. Sat.")
        self.assertEqual(join_sents([["don't", "stop"]]), "Don't stop.")
        self.assertEqual(join_sents([]), "")
        self.assertEqual(join_sents([[]]), "")

    def test_seed_is_stable(self):
        m = NGram(2)
        text = "the cat sat on the mat and the cat ran to the mat"
        m.train(text)
        a = m.generate(15, seed=7)
        b = m.generate(15, seed=7)
        self.assertEqual(a, b)
        self.assertLessEqual(len(a), 15)
        self.assertTrue(a)
        for w in a:
            self.assertIn(w, m.vocab)

    def test_context_and_backoff(self):
        m = NGram(3)
        m.train("alpha beta gamma")
        # ("zzz", "beta") was never counted but ("beta",) was
        self.assertEqual(m.generate(4, seed=1, context=("zzz", "beta")), ["gamma"])

    def test_unigram_stays_in_vocab(self):
        m = NGram(1)
        m.train("red blue red red")
        saw = False
        for s in range(8):
            out = m.generate(30, seed=s)
            if out:
                saw = True
            for w in out:
                self.assertIn(w, {"red", "blue"})
        # end token can win the first draw, just not every seed
        self.assertTrue(saw)

    def test_bad_n_words(self):
        m = NGram(1)
        m.train("hi")
        with self.assertRaises(ValueError):
            m.generate(-1)
        with self.assertRaises(ValueError):
            m.generate(True)

    def test_shorter_contexts_got_stored(self):
        m = NGram(2)
        m.train("a b")
        self.assertEqual(m.count((), "a"), 1)
        self.assertEqual(m.count((), "b"), 1)
        self.assertEqual(m.count((), END), 1)

    def test_sentences_do_not_glue(self):
        m = NGram(2)
        m.train("the cat sat. the dog ran.")
        self.assertEqual(m.count(("sat",), "the"), 0)
        self.assertEqual(m.count(("sat",), END), 1)
        self.assertEqual(m.count((START,), "the"), 2)
        self.assertEqual(m.count(("dog",), "ran"), 1)
        # decimal stays one chunk
        m2 = NGram(2)
        m2.train("see 3.14 now")
        self.assertEqual(m2.count(("3",), "14"), 1)
        self.assertEqual(m2.count(("14",), "now"), 1)


class TestRare(unittest.TestCase):
    def test_hapax_becomes_unk(self):
        m = NGram(1)
        self.assertEqual(m.train("cat cat dog mouse cat", min_count=2), 5)
        self.assertIn("cat", m.vocab)
        self.assertNotIn("dog", m.vocab)
        self.assertNotIn("mouse", m.vocab)
        self.assertEqual(m.count((), "cat"), 3)
        self.assertEqual(m.count((), UNK), 2)
        self.assertEqual(m.count((), "dog"), 0)
        # dog was never stored, so it reads as unk
        self.assertAlmostEqual(m.prob("dog", ()), m.prob(UNK, ()))

    def test_min_count_one_keeps_them(self):
        m = NGram(2)
        m.train("one cat")
        self.assertIn("one", m.vocab)
        self.assertIn("cat", m.vocab)
        self.assertNotIn(UNK, m.vocab)

    def test_bad_min_count(self):
        m = NGram(1)
        with self.assertRaises(ValueError):
            m.train("hi", min_count=0)
        with self.assertRaises(ValueError):
            m.train("hi", min_count=True)


class TestPerplexity(unittest.TestCase):
    def test_hand_worked_unigram(self):
        m = NGram(1)
        m.train("a b a")
        # predictions for "a b": a, b, end
        # counts a=2 b=1 end=1 total 4, V=4, k=1
        pa, pb, pe = 3 / 8, 2 / 8, 2 / 8
        import math
        want = math.exp(-(math.log(pa) + math.log(pb) + math.log(pe)) / 3)
        self.assertAlmostEqual(m.perplexity("a b"), want)

    def test_in_domain_beats_junk(self):
        m = NGram(2)
        m.train("the cat sat on the mat. the cat ran to the mat.")
        home = m.perplexity("the cat sat on the mat.")
        junk = m.perplexity("purple wagons invent soup.")
        self.assertLess(home, junk)
        self.assertTrue(home < float("inf"))

    def test_mle_blows_up_on_new_words(self):
        m = NGram(2)
        m.train("the cat sat")
        self.assertLess(m.perplexity("the cat sat", k=0), float("inf"))
        self.assertEqual(m.perplexity("totally new words", k=0), float("inf"))
        self.assertLess(m.perplexity("totally new words", k=1), float("inf"))

    def test_empty_and_bad(self):
        m = NGram(2)
        m.train("hello there")
        self.assertEqual(m.perplexity(" ... "), float("inf"))
        self.assertEqual(m.perplexity(""), float("inf"))
        with self.assertRaises(TypeError):
            m.perplexity(None)
        with self.assertRaises(ValueError):
            m.perplexity("hello", k=-1)

    def test_mix_saves_a_miss(self):
        m = NGram(2)
        m.train("the cat sat. the cat ran.")
        # "sat" is not how this text starts, so the plain bigram is 0
        plain = m.perplexity("sat the", k=0, interpolated=False)
        mixed = m.perplexity("sat the", k=0, interpolated=True)
        self.assertEqual(plain, float("inf"))
        self.assertLess(mixed, float("inf"))


class TestMix(unittest.TestCase):
    def _support(self, m):
        return m.vocab | {END, UNK}

    def test_hand_number(self):
        m = NGram(2)
        m.train("a b")
        # k=0 unigram b is 1/3, bigram b given a is 1, weights 1/3 and 2/3
        self.assertAlmostEqual(m.mix("b", ("a",), k=0), (1.0 / 3) * (1.0 / 3) + (2.0 / 3) * 1.0)

    def test_sums_to_one(self):
        m = NGram(3)
        m.k = 0.4
        m.train("the cat sat on the mat. the cat ran.")
        for ctx in [(), ("the",), ("the", "cat"), ("no", "way")]:
            mass = sum(m.mix(w, ctx) for w in self._support(m))
            self.assertAlmostEqual(mass, 1.0)

    def test_all_weight_on_top_matches_prob(self):
        m = NGram(2)
        m.train("the cat sat. the dog sat.")
        m.set_weights([0.0, 1.0])
        self.assertAlmostEqual(m.mix("sat", ("cat",)), m.prob("sat", ("cat",)))
        m.set_weights([1.0, 0.0])
        # unigram view
        self.assertAlmostEqual(m.mix("sat", ("cat",), k=0), m._order_prob("sat", (), 0))

    def test_bad_weights(self):
        m = NGram(2)
        with self.assertRaises(ValueError):
            m.set_weights([0.2, 0.2])
        with self.assertRaises(ValueError):
            m.set_weights([1.0])
        with self.assertRaises(ValueError):
            m.set_weights([-0.2, 1.2])


class TestNext(unittest.TestCase):
    def test_top_after_the(self):
        m = NGram(2)
        m.train("the cat sat. the cat ran. the dog sat.")
        rows = m.next_words(("the",), limit=3, k=0)
        self.assertEqual(rows[0][1], "cat")
        probs = [p for p, w in rows]
        self.assertEqual(probs, sorted(probs, reverse=True))
        self.assertEqual(len(rows), 3)

    def test_bad_limit(self):
        m = NGram(1)
        m.train("hi")
        with self.assertRaises(ValueError):
            m.next_words(limit=0)
        with self.assertRaises(ValueError):
            m.next_words(limit=True)


class TestCli(unittest.TestCase):
    def test_notes_sample_is_stable(self):
        import os
        import subprocess
        import sys
        root = os.path.dirname(os.path.abspath(__file__))
        cmd = [sys.executable, "main.py", "notes.txt", "-n", "3", "--words", "18", "--seed", "2", "--ppl", "notes.txt"]
        a = subprocess.run(cmd, cwd=root, capture_output=True, text=True)
        b = subprocess.run(cmd, cwd=root, capture_output=True, text=True)
        self.assertEqual(a.returncode, 0, a.stderr)
        self.assertEqual(a.stdout, b.stdout)
        self.assertIn("trained on", a.stdout)
        self.assertIn("perplexity", a.stdout)
        lines = [ln for ln in a.stdout.splitlines() if ln.strip()]
        words = lines[-1].split()
        self.assertGreater(len(words), 8)
        self.assertLessEqual(len(words), 18)
        self.assertIn(".", lines[-1])

    def test_next_flag(self):
        import os
        import subprocess
        import sys
        root = os.path.dirname(os.path.abspath(__file__))
        cmd = [sys.executable, "main.py", "notes.txt", "--next", "the notes", "--words", "10", "--seed", "1"]
        r = subprocess.run(cmd, cwd=root, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("next:", r.stdout)
        # the sample stays on the last line, after the ranking
        lines = [ln for ln in r.stdout.splitlines() if ln.strip()]
        self.assertTrue(lines[-1].endswith("."))
        self.assertLess(r.stdout.index("next:"), r.stdout.rindex(lines[-1]))

    def test_temp_changes_the_sample(self):
        import os
        import subprocess
        import sys
        root = os.path.dirname(os.path.abspath(__file__))
        base = [sys.executable, "main.py", "notes.txt", "-n", "3", "--words", "20", "--seed", "2"]
        cold = subprocess.run(base + ["--temp", "0.4"], cwd=root, capture_output=True, text=True)
        hot = subprocess.run(base + ["--temp", "1.8"], cwd=root, capture_output=True, text=True)
        self.assertEqual(cold.returncode, 0, cold.stderr)
        self.assertEqual(hot.returncode, 0, hot.stderr)
        self.assertNotEqual(cold.stdout.splitlines()[-1], hot.stdout.splitlines()[-1])

    def test_missing_file(self):
        import os
        import subprocess
        import sys
        root = os.path.dirname(os.path.abspath(__file__))
        r = subprocess.run([sys.executable, "main.py", "nope.txt"], cwd=root, capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)


if __name__ == "__main__":
    unittest.main()
