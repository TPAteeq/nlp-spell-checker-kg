"""Intelligent context-aware spell checker (Task A).

Pipeline for every word token
-----------------------------
1. Protection: numbers, URLs, abbreviations, mixed-case technical terms,
   domain terminology and proper nouns are recognised and left untouched
   (proper nouns that are near-misses of a known proper noun, e.g.
   "Wensday", are still flagged).
2. Detection
   * non-word error  : token is not in the dictionary (incl. inflections).
   * real-word error : token is a valid word, but a confusable alternative
     (confusion set or edit-distance-1 neighbour) is far more probable in the
     surrounding context (noisy channel, Mays, Damerau & Mercer 1991).
3. Candidate generation
   * edit distance 1 and 2 (insertion, deletion, substitution, transposition)
   * phonetic similarity (same Metaphone key, e.g. "fone" -> "phone")
   * domain lexicon / confusion sets
4. Ranking: a log-linear noisy-channel model

       score(c) = -beta * d_w(x, c)            (error model, weighted DL distance)
                  + gamma * [metaphone(x) == metaphone(c)]
                  + lam   * log P(context | c)  (Kneser-Ney trigram window)
                  + mu    * log P(c)            (wordfreq unigram prior)

   Scores are turned into a posterior with a softmax over the candidate set
   (for real-word checks the original word competes with a prior bonus
   `rw_bias`, i.e. "the writer probably meant what they typed").
5. Decision: the top candidate is applied only when its posterior >= tau,
   otherwise the original word is retained and the candidates are offered to
   the user (insufficient evidence => no automatic change).
"""
import math
import os
import string
from dataclasses import dataclass, field, asdict
from typing import List, Optional

from .edit_distance import weighted_distance, lexical_similarity
from .resources import load_resources, phonetic_key, DATA_DIR, _read_list
from .tokenizer import tokenize

LN10 = math.log(10)


@dataclass
class Candidate:
    word: str
    distance: float
    operations: list
    lexical_similarity: float
    phonetic_match: bool
    context_logprob: float
    frequency_zipf: float
    sources: list = field(default_factory=list)
    context_score: float = 0.0     # softmax-normalised contextual relevance
    raw_score: float = 0.0         # log-linear score
    final_score: float = 0.0       # posterior probability (ranking score)
    extra: dict = field(default_factory=dict)   # used by the KG extension

    def to_dict(self):
        d = asdict(self)
        for k in ("lexical_similarity", "context_logprob", "context_score",
                  "raw_score", "final_score", "distance", "frequency_zipf"):
            d[k] = round(d[k], 4)
        d["operations"] = [f"{op} ({detail})" for op, detail in self.operations]
        return d


@dataclass
class Issue:
    index: int
    start: int
    end: int
    original: str
    error_type: str                # non-word | real-word | proper-noun
    candidates: List[Candidate]
    suggestion: Optional[str]
    action: str                    # correct | keep
    confidence: float
    reason: str
    context_entities: list = field(default_factory=list)   # KG extension

    def to_dict(self):
        d = asdict(self)
        d["candidates"] = [c.to_dict() for c in self.candidates]
        d["confidence"] = round(self.confidence, 4)
        return d


def _softmax(values):
    if not values:
        return []
    m = max(values)
    exps = [math.exp(v - m) for v in values]
    s = sum(exps)
    return [e / s for e in exps]


def match_case(template: str, word: str) -> str:
    if template.isupper() and len(template) > 1:
        return word.upper()
    if template[:1].isupper():
        return word[:1].upper() + word[1:]
    return word


class IntelligentSpellChecker:
    """Context-aware spell checker. See module docstring for the method."""

    # Default parameters, selected by grid search on the development set
    # (data/dev_task_a.json) with evaluation/tune_weights.py.
    # (results/tuning_task_a.json). gamma is fixed a priori (small bonus).
    DEFAULTS = dict(beta=3.0, gamma=0.5, lam=0.5, mu=0.0, tau=0.35,
                    rw_bias=1.0, rw_conf_cost=0.0, rw_edit_penalty=0.5, max_candidates=8,
                    rw_min_zipf=3.0)

    def __init__(self, lang="en", **params):
        self.lang = lang
        self.res = load_resources(lang)
        self.params = {**self.DEFAULTS, **params}
        self.domain_terms = {w.lower() for w in _read_list("domain_terms.txt")}
        self.abbreviations = {w.lower() for w in _read_list("abbreviations.txt")}
        self.confusion = {}
        for line in _read_list("confusion_sets.txt"):
            words = line.split()
            for w in words:
                self.confusion.setdefault(w, set()).update(x for x in words if x != w)
        self.user_dictionary = set()
        self._cand_cache, self._ctx_cache = {}, {}
        letters = string.ascii_lowercase + ("'" if lang == "en" else "áéíóúñü")
        self.alphabet = letters
        # proper nouns we are confident about (gazetteer minus first names) for
        # detecting misspelled proper nouns
        self.known_proper = {w.lower(): w for w in _read_list("proper_nouns_extra.txt")}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def add_to_dictionary(self, word: str):
        self.user_dictionary.add(word.lower())

    def check(self, text: str) -> dict:
        tokens = tokenize(text)
        words = [t for t in tokens if t.is_word]
        # provisional context = original words lowercased; non-words are
        # replaced by their best lexical candidate so they do not poison the
        # context of their neighbours.
        ctx_words = {t.index: t.text.lower() for t in words}
        issues, protected = [], []
        self.begin_text(tokens)

        status = {}
        for t in words:
            self.begin_token(tokens, t, ctx_words)
            reason = self.protection_reason(t)
            if reason and not reason.startswith("ERR:"):
                protected.append({"index": t.index, "token": t.text, "reason": reason})
                status[t.index] = ("protected", reason)
            elif reason and reason.startswith("ERR:"):
                status[t.index] = ("proper-noun", reason[4:])
            elif not self.is_valid(t.text):
                status[t.index] = ("non-word", "")
                cands = self.generate_candidates(t.text.lower())
                if cands:
                    best = min(cands, key=lambda c: (c[1] - 0.25 * self.zipf(c[0])))
                    ctx_words[t.index] = best[0]
            else:
                status[t.index] = ("valid", "")

        corrected = {}
        for t in words:
            kind, info = status[t.index]
            if kind == "protected":
                continue
            left, right = self._context(tokens, t.index, ctx_words)
            self.begin_token(tokens, t, ctx_words)
            issue = None
            if kind == "non-word":
                issue = self._handle_nonword(t, left, right)
            elif kind == "proper-noun":
                issue = self._handle_proper_noun(t, info)
            elif kind == "valid":
                issue = self._handle_realword(t, left, right)
            if issue:
                issues.append(issue)
                if issue.action == "correct":
                    corrected[t.index] = match_case(t.text, issue.suggestion)
                    ctx_words[t.index] = issue.suggestion.lower()

        corrected_text = self.apply(text, tokens, corrected)
        return {
            "original_text": text,
            "corrected_text": corrected_text,
            "tokens": [{"index": t.index, "text": t.text, "start": t.start, "end": t.end}
                       for t in tokens],
            "issues": [i.to_dict() for i in issues],
            "protected": protected,
            "params": self.params,
        }

    @staticmethod
    def apply(text, tokens, replacements):
        out, pos = [], 0
        for t in tokens:
            if t.index in replacements:
                out.append(text[pos:t.start])
                out.append(replacements[t.index])
                pos = t.end
        out.append(text[pos:])
        return "".join(out)

    # ------------------------------------------------------------------
    # Validity / protection
    # ------------------------------------------------------------------
    def is_valid(self, word: str) -> bool:
        w = word.lower()
        return (w in self.user_dictionary or w in self.domain_terms
                or self.in_lexicon(w))

    def protection_reason(self, tok) -> Optional[str]:
        """Why a token must not be corrected (None = check it normally).

        A return value starting with 'ERR:' means the token looks like a
        misspelled proper noun and carries the suggested canonical form.
        """
        w = tok.text
        lw = w.lower()
        if lw in self.user_dictionary:
            return "user dictionary"
        if lw in self.domain_terms:
            return "domain terminology"
        if lw in self.abbreviations or (w.isupper() and len(w) >= 2):
            return "abbreviation / acronym"
        if any(c.isupper() for c in w[1:]) and not w.isupper():
            return "mixed-case technical term / brand"
        if w[:1].isupper():
            if self.in_lexicon(lw):
                if not tok.sent_initial and self.is_proper_noun(lw) and self.zipf(lw) < 4.5:
                    return "known proper noun"
                return None                       # ordinary capitalised word
            if self.is_proper_noun(lw):
                return "known proper noun"
            # OOV capitalised word: misspelled known proper noun?
            near = self._near_proper_noun(lw)
            if near:
                return "ERR:" + near
            if not tok.sent_initial:
                return "unknown proper noun (preserved)"
            # sentence-initial OOV word: treat as an ordinary word unless it has
            # no plausible dictionary correction (then likely a name)
            if not self.generate_candidates(lw, limit_distance=1.5):
                return "unknown proper noun (preserved)"
        return None

    def _near_proper_noun(self, lw):
        """Closest gazetteer proper noun (weighted distance <= 1.5, or <= 2.5
        when the Metaphone codes agree, e.g. 'Wensday' ~ 'Wednesday')."""
        if len(lw) < 4:
            return None
        key = phonetic_key(lw)
        best, best_d = None, 99.0
        for p, canon in self.known_proper.items():
            if abs(len(p) - len(lw)) > 3:
                continue
            d = weighted_distance(lw, p)
            limit = 2.5 if phonetic_key(p) == key else 1.5
            if d <= limit and d < best_d:
                best, best_d = canon, d
        return best

    # ------------------------------------------------------------------
    # Candidate generation
    # ------------------------------------------------------------------
    def _edits1(self, w):
        splits = [(w[:i], w[i:]) for i in range(len(w) + 1)]
        deletes = [a + b[1:] for a, b in splits if b]
        transposes = [a + b[1] + b[0] + b[2:] for a, b in splits if len(b) > 1]
        replaces = [a + c + b[1:] for a, b in splits if b for c in self.alphabet]
        inserts = [a + c + b for a, b in splits for c in self.alphabet]
        return set(deletes + transposes + replaces + inserts)

    def generate_candidates(self, w, limit_distance=2.0):
        """Return [(candidate, distance, sources)] for an observed word."""
        key = (w, limit_distance)
        if key not in self._cand_cache:
            self._cand_cache[key] = self._generate_candidates(w, limit_distance)
        return self._cand_cache[key]

    def _ctx_lp(self, left, word, right):
        key = (tuple(left), word, tuple(right), self.context_lang())
        if key not in self._ctx_cache:
            self._ctx_cache[key] = self.lm_for_context().context_logprob(left, word, right)
        return self._ctx_cache[key]

    def _generate_candidates(self, w, limit_distance=2.0, resources=None):
        """Candidates from the given (lang, resources) pairs (default: all).

        Sources are tagged with their language only when several languages
        are searched, e.g. "edit-1 [es]".
        """
        resources = resources if resources is not None else self.candidate_resources()
        multi = len(resources) > 1
        found = {}

        def add(c, src, d=None):
            if c == w:
                return
            if c in found:
                found[c][2].add(src)
                return
            d = weighted_distance(w, c) if d is None else d
            if d <= limit_distance or (src.startswith("phonetic") and d <= max(limit_distance, 2.5)):
                found[c] = [c, d, {src}]

        for lang, res in resources:
            sugg = res.suggestable
            tag = f" [{lang}]" if multi else ""
            e1 = self._edits1(w)
            for c in e1:
                if c in sugg or c in self.domain_terms:
                    add(c, "edit-1" + tag)
            if len(w) >= 3:
                for e in e1:
                    for c in self._edits1(e):
                        if c in sugg or c in self.domain_terms:
                            add(c, "edit-2" + tag)
            key = phonetic_key(w)
            if key:
                for c in res.phonetic_index.get(key, ()):
                    if abs(len(c) - len(w)) <= 3:
                        add(c, "phonetic" + tag)
        return [(c, d, sorted(s)) for c, d, s in found.values()]

    # ------------------------------------------------------------------
    # Language-resource hooks (overridden by the multilingual checker)
    # ------------------------------------------------------------------
    def begin_text(self, tokens):
        """Called once per text before checking (e.g. language identification)."""

    def begin_token(self, tokens, tok, ctx_words):
        """Called before a token is scored (e.g. entity linking of its context)."""

    def candidate_resources(self):
        return [(self.lang, self.res)]

    def lm_for_context(self):
        return self.res.lm

    def context_lang(self):
        return self.lang

    def zipf(self, w):
        return self.res.zipf(w)

    def in_lexicon(self, w):
        return self.res.in_lexicon(w)

    def is_proper_noun(self, lw):
        return lw in self.res.proper_nouns

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------
    def _context(self, tokens, idx, ctx_words):
        """Two words of left and right context inside the same sentence."""
        sent = tokens[idx].sent_id
        left, right = [], []
        j = idx - 1
        while j >= 0 and len(left) < 2 and tokens[j].sent_id == sent:
            if tokens[j].index in ctx_words:
                left.insert(0, ctx_words[tokens[j].index])
            elif tokens[j].text[0].isdigit():
                left.insert(0, "<num>")
            j -= 1
        j = idx + 1
        while j < len(tokens) and len(right) < 2 and tokens[j].sent_id == sent:
            if tokens[j].index in ctx_words:
                right.append(ctx_words[tokens[j].index])
            elif tokens[j].text[0].isdigit():
                right.append("<num>")
            j += 1
        if len(right) < 2:
            right.append("</s>")
        return left, right

    def score_candidates(self, observed, cand_tuples, left, right, original_bias=None):
        """Build Candidate objects and compute all ranking scores.

        original_bias: if not None, the observed word itself competes as a
        candidate with this channel bonus (real-word checking).
        """
        p = self.params
        obs_key = phonetic_key(observed)
        cands = []
        for word, dist, sources in cand_tuples:
            d, ops = weighted_distance(observed, word, with_ops=True)
            channel = d                               # cost used by the error model
            if "confusion-set" in sources:
                channel = min(d, p["rw_conf_cost"])
            elif original_bias is not None:
                channel = d + p["rw_edit_penalty"]    # non-confusion-set real-word alternative
            c = Candidate(
                word=word, distance=d, operations=ops,
                lexical_similarity=lexical_similarity(observed, word, d),
                phonetic_match=bool(obs_key) and phonetic_key(word) == obs_key,
                context_logprob=self._ctx_lp(left, word, right),
                frequency_zipf=self.zipf(word),
                sources=list(sources))
            c.extra["channel_cost"] = round(channel, 3)
            cands.append(c)
        if original_bias is not None:
            cands.append(Candidate(
                word=observed, distance=0.0, operations=[], lexical_similarity=1.0,
                phonetic_match=True,
                context_logprob=self._ctx_lp(left, observed, right),
                frequency_zipf=self.zipf(observed), sources=["original"]))
        for c in cands:
            c.raw_score = self.base_score(c, original_bias)
        self.adjust_scores(cands, observed, left, right)
        self._finalise(cands)
        return cands

    def base_score(self, c, original_bias=None):
        p = self.params
        if "original" in c.sources:
            channel = original_bias
        else:
            cost = c.extra.get("channel_cost", c.distance)
            channel = -p["beta"] * cost + (p["gamma"] if c.phonetic_match else 0.0)
        return (channel + p["lam"] * c.context_logprob
                + p["mu"] * max(c.frequency_zipf, 0.5) * LN10)

    def adjust_scores(self, cands, observed, left, right):
        """Hook for extensions (the knowledge-graph checker overrides it)."""
        return

    def _finalise(self, cands):
        post = _softmax([c.raw_score for c in cands])
        ctx = _softmax([c.context_logprob for c in cands])
        for c, pp, cc in zip(cands, post, ctx):
            c.final_score, c.context_score = pp, cc
        cands.sort(key=lambda c: -c.final_score)

    # ------------------------------------------------------------------
    # Error handlers
    # ------------------------------------------------------------------
    def _handle_nonword(self, t, left, right):
        w = t.text.lower()
        tuples = self.generate_candidates(w) if "-" not in w else []
        if not tuples:
            return Issue(t.index, t.start, t.end, t.text, "non-word", [], None, "keep", 0.0,
                         "Not in dictionary and no candidate within edit distance 2 "
                         "or phonetic match: original retained.")
        # pre-filter by lexical + frequency so scoring stays fast
        tuples.sort(key=lambda x: x[1] - 0.15 * self.zipf(x[0]))
        tuples = tuples[: self.params["max_candidates"] * 3]
        cands = self.score_candidates(w, tuples, left, right)[: self.params["max_candidates"]]
        best = cands[0]
        if best.final_score >= self.params["tau"]:
            action = "correct"
            reason = (f"Non-word; top candidate's posterior {best.final_score:.2f} >= "
                      f"tau={self.params['tau']}, so it is applied automatically.")
        else:
            action = "keep"
            reason = (f"Non-word, but evidence is insufficient (top posterior "
                      f"{best.final_score:.2f} < tau={self.params['tau']}); original kept, "
                      f"candidates offered.")
        return Issue(t.index, t.start, t.end, t.text, "non-word", cands,
                     match_case(t.text, best.word), action, best.final_score, reason)

    def _handle_proper_noun(self, t, canonical):
        d, ops = weighted_distance(t.text.lower(), canonical.lower(), with_ops=True)
        c = Candidate(canonical, d, ops, lexical_similarity(t.text, canonical, d),
                      phonetic_key(t.text) == phonetic_key(canonical), 0.0,
                      self.zipf(canonical.lower()), ["proper-noun gazetteer"],
                      1.0, 0.0, 1.0)
        return Issue(t.index, t.start, t.end, t.text, "proper-noun", [c], canonical,
                     "correct", 1.0, "Capitalised unknown word close to a known proper noun.")

    def realword_candidates(self, w):
        out = []
        for c in self.confusion.get(w, ()):
            out.append((c, None, ["confusion-set"]))
        conf = self.confusion.get(w, set())
        for c in self._edits1(w):
            if (c != w and c not in conf and c in self.res.suggestable
                    and self.zipf(c) >= self.params["rw_min_zipf"] and len(c) > 1):
                out.append((c, None, ["edit-1"]))
        return out

    def _handle_realword(self, t, left, right):
        w = t.text.lower()
        if "-" in w or (len(w) < 2 and w not in self.confusion):
            return None
        tuples = self.realword_candidates(w)
        if not tuples:
            return None
        cands = self.score_candidates(w, tuples, left, right,
                                      original_bias=self.params["rw_bias"])
        best = cands[0]
        if "original" in best.sources:
            return None
        orig_all = cands
        cands = cands[: self.params["max_candidates"]]
        if best.final_score >= self.params["tau"]:
            orig = next(c for c in orig_all if "original" in c.sources)
            action = "correct"
            reason = (f"Valid word, but in this context the alternative scores higher than the "
                      f"typed word (posterior {best.final_score:.3f} vs {orig.final_score:.3f}): "
                      f"likely real-word error.")
        else:
            action = "keep"
            reason = ("Possible real-word error, but evidence is insufficient; "
                      "original kept.")
        return Issue(t.index, t.start, t.end, t.text, "real-word", cands,
                     match_case(t.text, best.word), action, best.final_score, reason)
