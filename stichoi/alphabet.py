"""Greek letters as numbers 0 to 23. 24 stands for a place where the letter is unknown."""
import re
import unicodedata

import numpy as np

LETTERS = "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ"
UNKNOWN = 24
_INDEX = {c: i for i, c in enumerate(LETTERS)}
_INDEX["Ϲ"] = _INDEX["Σ"]
# how often each letter occurs in Greek prose; the reader's evidence is measured against this
FREQUENCY = np.array([.108, .006, .016, .024, .10, .003, .036, .012, .095, .037, .03, .032, .09, .004, .105, .037, .037, .08, .08, .048,
                      .008, .009, .002, .031])
FREQUENCY /= FREQUENCY.sum()


# Latin letters that look the same and slip into typed Greek; they count as Greek inside a word that has Greek letters
_ALIKE = str.maketrans("ABEZHIKMNOPTYXCoavuick", "ΑΒΕΖΗΙΚΜΝΟΡΤΥΧϹοανυιϲκ")


def _letter(c):
    return None if c == "\u0345" else _INDEX.get(c.upper()[:1])         # iota subscript: written by some scribes only, so dropped


def encode(text, gap="\x01"):
    """Letters of `text` without accents, spaces and punctuation. `gap` marks a hole in the papyrus."""
    out = []
    for c in unicodedata.normalize("NFD", text):
        i = _letter(c)
        if i is not None:
            out.append(i)
        elif c == gap:
            out.append(UNKNOWN)
    return np.array(out, np.uint8)


def transcribed(line, lost=False):
    """One line in the usual editor's marks: [restored] letters, lone underdots and dots inside or before a word are unknown, dotted letters count as read.
    A single dot after a word is a full stop."""
    out, lost = [], lost
    line = unicodedata.normalize("NFD", line).replace("\u0323\u0323", "\u0323")
    line = re.sub(r"\S+", lambda w: w[0].translate(_ALIKE) if any(_letter(c) is not None for c in w[0]) else w[0], line)
    line = re.sub(r"(?<=\w)([\u0300-\u036f\])}>]*)\.(?=\s|$)", r"\1", line)
    for c in line:
        if c == "[":
            lost = True
        elif c == "]":
            lost = False
        elif c == "\u0323" and out and out[-1] == " ":
            out[-1] = UNKNOWN
        elif c.isspace():
            out.append(" ")
        elif c in ".?":
            out.append(UNKNOWN)
        else:
            i = _letter(c)
            if i is not None:
                out.append(UNKNOWN if lost else i)
    return np.array([x for x in out if x != " "], np.uint8)


def decode(a, unknown="·"):
    return "".join(LETTERS[i] if i < 24 else unknown for i in a)
