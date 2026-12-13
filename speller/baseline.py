"""Conventional dictionary + edit-distance spell checker (baseline).

This mirrors the classic approach (e.g. Norvig's corrector / early Unix
`spell`):
* a word is an error iff its lowercase form is not in the dictionary,
* candidates are dictionary words at edit distance 1 (else 2),
* the most frequent candidate wins,
* no context, no real-word detection, no proper-noun/abbreviation/domain
  handling, and every flagged word is always corrected.
It uses the same base dictionary and frequency list as the intelligent
checker, so differences in the evaluation come from the added techniques.
"""
import string

from .resources import load_resources
from .tokenizer import tokenize
from .checker import match_case, IntelligentSpellChecker


class BaselineSpellChecker:
    def __init__(self, lang="en"):
        self.res = load_resources(lang)
        self.alphabet = string.ascii_lowercase + ("'" if lang == "en" else "áéíóúñü")
        self.user_dictionary = set()

    def add_to_dictionary(self, word):
        self.user_dictionary.add(word.lower())

    def _edits1(self, w):
        splits = [(w[:i], w[i:]) for i in range(len(w) + 1)]
        return set([a + b[1:] for a, b in splits if b]
                   + [a + b[1] + b[0] + b[2:] for a, b in splits if len(b) > 1]
                   + [a + c + b[1:] for a, b in splits if b for c in self.alphabet]
                   + [a + c + b for a, b in splits for c in self.alphabet])

    def candidates(self, w):
        known = lambda ws: {x for x in ws if x in self.res.suggestable}
        c1 = known(self._edits1(w))
        if c1:
            return c1, 1
        c2 = known(e2 for e1 in self._edits1(w) for e2 in self._edits1(e1))
        return c2, 2

    def check(self, text):
        tokens = tokenize(text)
        issues, repl = [], {}
        for t in tokens:
            if not t.is_word:
                continue
            w = t.text.lower()
            if self.res.in_lexicon(w) or w in self.user_dictionary:
                continue
            cands, dist = self.candidates(w)
            ranked = sorted(cands, key=lambda c: -self.res.zipf(c))[:8]
            sugg = match_case(t.text, ranked[0]) if ranked else None
            issues.append({
                "index": t.index, "start": t.start, "end": t.end, "original": t.text,
                "error_type": "non-word",
                "candidates": [{"word": c, "distance": dist,
                                "frequency_zipf": round(self.res.zipf(c), 3),
                                "final_score": round(self.res.zipf(c), 3)} for c in ranked],
                "suggestion": sugg, "action": "correct" if sugg else "keep",
                "confidence": 1.0 if sugg else 0.0,
                "reason": "Not in dictionary; most frequent candidate at minimum edit distance.",
            })
            if sugg:
                repl[t.index] = sugg
        return {"original_text": text,
                "corrected_text": IntelligentSpellChecker.apply(text, tokens, repl),
                "tokens": [{"index": t.index, "text": t.text, "start": t.start, "end": t.end}
                           for t in tokens],
                "issues": issues, "protected": []}
