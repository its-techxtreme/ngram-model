import unittest

from ngram import END, START, NGram, tokenize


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
    def test_mle_bigram(self):
        m = NGram(2)
        m.train("the cat sat")
        m.train("the cat ran")
        self.assertAlmostEqual(m.prob("cat", ("the",)), 1.0)
        self.assertAlmostEqual(m.prob("sat", ("cat",)), 0.5)
        self.assertAlmostEqual(m.prob("ran", ("cat",)), 0.5)
        self.assertEqual(m.prob("dog", ("the",)), 0.0)

    def test_unseen_context_is_zero(self):
        m = NGram(2)
        m.train("the cat")
        self.assertEqual(m.prob("cat", ("dog",)), 0.0)

    def test_unigram_probs(self):
        m = NGram(1)
        m.train("a b a")
        # a a b and the end token, 4 events
        self.assertAlmostEqual(m.prob("a", ()), 0.5)
        self.assertAlmostEqual(m.prob("b", ("ignored",)), 0.25)
        self.assertAlmostEqual(m.prob(END, ()), 0.25)

    def test_known_context_sums_to_one(self):
        m = NGram(3)
        m.train("the cat sat on the mat")
        ctx = ("the", "cat")
        got = m.prob("sat", ctx) + m.prob("mat", ctx) + m.prob(END, ctx)
        self.assertAlmostEqual(got, 1.0)

    def test_long_context_gets_trimmed(self):
        m = NGram(2)
        m.train("the cat")
        self.assertAlmostEqual(m.prob("cat", ("xx", "the")), 1.0)

    def test_short_context_pads_with_start(self):
        m = NGram(3)
        m.train("hi there")
        self.assertAlmostEqual(m.prob("hi", ()), 1.0)


if __name__ == "__main__":
    unittest.main()
