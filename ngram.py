import re

# keep letters numbers and apostrophes, junk the rest
_word = re.compile(r"[a-z0-9']+")


def tokenize(text):
    if not isinstance(text, str):
        raise TypeError("text has to be a string")
    return _word.findall(text.lower())
