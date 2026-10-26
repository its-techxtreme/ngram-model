import unittest

from ngram import tokenize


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


if __name__ == "__main__":
    unittest.main()
