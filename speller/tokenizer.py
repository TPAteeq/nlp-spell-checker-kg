"""Span-preserving tokenisation and sentence splitting.

Tokens keep their character offsets so the web UI can highlight errors in
place and so corrections can be applied without disturbing whitespace or
punctuation.
"""
import re
from dataclasses import dataclass

LETTERS = "A-Za-zÀ-ÖØ-öø-ÿ"
# word (with internal apostrophes/hyphens), number, url/email, or single symbol
TOKEN_RE = re.compile(
    rf"(?:https?://\S+|www\.\S+|[\w.+-]+@[\w-]+\.[\w.]+)"          # url / email
    rf"|[{LETTERS}0-9]+(?:['’\-][{LETTERS}0-9]+)*"                    # word-like
    rf"|[^\s]"                                                         # symbol
)
WORD_RE = re.compile(rf"^[{LETTERS}]+(?:['’\-][{LETTERS}]+)*$")
SENT_END = {".", "!", "?"}
# a period after these does not end a sentence
NO_SPLIT_AFTER = {"dr", "mr", "mrs", "ms", "prof", "st", "vs", "jr", "sr", "inc",
                  "ltd", "fig", "sra", "dra"}


@dataclass
class Token:
    text: str
    start: int
    end: int
    index: int            # position in the token list
    sent_id: int          # sentence number
    sent_initial: bool    # first word-like token of its sentence

    @property
    def is_word(self) -> bool:
        return bool(WORD_RE.match(self.text))


def tokenize(text: str):
    """Return a list of Token objects with offsets and sentence ids."""
    tokens, sent_id, expect_initial = [], 0, True
    for i, m in enumerate(TOKEN_RE.finditer(text)):
        tok = m.group(0)
        is_wordlike = tok[0].isalnum()
        t = Token(tok, m.start(), m.end(), i, sent_id, expect_initial and is_wordlike)
        tokens.append(t)
        if is_wordlike:
            expect_initial = False
        prev = tokens[-2].text.lower() if len(tokens) > 1 else ""
        if tok in SENT_END and not (tok == "." and prev in NO_SPLIT_AFTER):
            sent_id += 1
            expect_initial = True
    return tokens


def word_tokens(text: str):
    """Simple list of word strings (used by corpus builders / evaluation)."""
    return [t.text for t in tokenize(text)]
