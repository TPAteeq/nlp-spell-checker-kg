"""Language resources: lexicon, frequency prior, phonetic index, n-gram LM.

Everything is built once from openly available corpora and cached as a
pickle in ./cache so that subsequent start-ups take ~1-2 seconds.

English
    * Dictionary  : NLTK `words` (Unix word list, 235k) + vocabulary of the
                    Brown and Reuters corpora (count >= 3) + very frequent
                    modern words from `wordfreq` (Zipf >= 3.5, e.g. "online").
    * Frequencies : wordfreq Zipf scale (log10 frequency per billion words).
    * Context LM  : interpolated Kneser-Ney bigram + trigram model trained on
                    Brown (balanced genres) + Reuters (news/finance), ~2.3M words.
Spanish (Task B)
    * Dictionary  : CESS-ESP treebank vocabulary + wordfreq (Zipf >= 3.0).
    * Context LM  : Kneser-Ney model trained on CESS-ESP (~190k words).
"""
import math
import os
import pickle
import re
from collections import Counter, defaultdict

import jellyfish
import nltk
from wordfreq import top_n_list, zipf_frequency

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA_DIR = os.path.join(ROOT, "data")
CACHE_DIR = os.path.join(ROOT, "cache")
NLTK_DIR = os.path.join(ROOT, "nltk_data")
if NLTK_DIR not in nltk.data.path:
    nltk.data.path.insert(0, NLTK_DIR)

CACHE_VERSION = 5
ALPHA_RE = re.compile(r"^[a-zà-öø-ÿ]+(?:'[a-z]+)?$")


def phonetic_key(word: str) -> str:
    """Metaphone code (handles accented letters by stripping diacritics)."""
    import unicodedata
    plain = unicodedata.normalize("NFKD", word).encode("ascii", "ignore").decode()
    if not plain:
        return ""
    try:
        return jellyfish.metaphone(plain)
    except Exception:
        return ""


# --------------------------------------------------------------------------
# N-gram language model
# --------------------------------------------------------------------------
class KneserNeyLM:
    """Interpolated Kneser-Ney trigram LM with a wordfreq unigram floor.

    P_KN(w | v)    = max(c(v,w) - D, 0)/c(v) + D * N1+(v .)/c(v) * P_cont(w)
    P(w | u, v)    = max(c(u,v,w) - D, 0)/c(u,v) + gamma(u,v) * P_KN(w|v)
                     gamma(u,v) = 1 - sum_kept (c(u,v,w') - D) / c(u,v)
                     (singleton trigrams are pruned; c(u,v) is counted before
                      pruning, so their mass moves to the bigram backoff)
    P_cont(w)      = 0.9 * N1+(. w)/N1+(. .) + 0.1 * P_wordfreq(w)

    The wordfreq floor gives sensible probabilities to words that never
    occur in the (small) training corpus instead of an arbitrary constant.
    """

    D = 0.75

    def __init__(self, lang: str = "en"):
        self.lang = lang
        self.uni = Counter()
        self.bi = Counter()
        self.tri = Counter()
        self.cont = Counter()           # N1+(. w)
        self.follow = Counter()         # N1+(v .)
        self.n_bigram_types = 1

    def train(self, sentences):
        for sent in sentences:
            toks = ["<s>", "<s>"] + sent + ["</s>"]
            for i in range(2, len(toks)):
                self.uni[toks[i]] += 1
                self.bi[(toks[i - 1], toks[i])] += 1
                self.tri[(toks[i - 2], toks[i - 1], toks[i])] += 1
        # history counts include <s>
        self.hist = Counter()
        for (v, w), c in self.bi.items():
            self.hist[v] += c
            self.cont[w] += 1
            self.follow[v] += 1
        self.n_bigram_types = max(1, len(self.bi))
        # history totals c(u,v) come from ALL trigrams, before pruning
        self.hist2 = Counter()
        for (u, v, w), c in self.tri.items():
            self.hist2[(u, v)] += c
        # prune singleton trigrams to keep memory small; their probability mass
        # is not lost but moves to the backoff (bigram) term
        self.tri = Counter({k: c for k, c in self.tri.items() if c >= 2})
        self.kept_mass = Counter()
        for (u, v, w), c in self.tri.items():
            self.kept_mass[(u, v)] += c - self.D
        return self

    def p_cont(self, w):
        p_wf = 10 ** (zipf_frequency(w, self.lang) - 9) if w not in ("<s>", "</s>") else 1e-3
        return 0.9 * self.cont.get(w, 0) / self.n_bigram_types + 0.1 * max(p_wf, 1e-9)

    def p_bigram(self, w, v):
        cv = self.hist.get(v, 0)
        if cv == 0:
            return self.p_cont(w)
        c = self.bi.get((v, w), 0)
        return max(c - self.D, 0) / cv + self.D * self.follow[v] / cv * self.p_cont(w)

    def p(self, w, u, v):
        cuv = self.hist2.get((u, v), 0)
        pb = self.p_bigram(w, v)
        if cuv == 0:
            return pb
        c = self.tri.get((u, v, w), 0)
        backoff = 1.0 - self.kept_mass.get((u, v), 0.0) / cuv   # mass left for unseen/pruned words
        return max(c - self.D, 0) / cuv + backoff * pb

    def context_logprob(self, left, word, right):
        """log P of the window around `word` (left = 2 previous words, right = 2 next).

        Scores every trigram that contains `word`, which captures both the
        left and the right context (as in Mays, Damerau & Mercer, 1991).
        """
        l2, l1 = (["<s>", "<s>"] + list(left))[-2:]
        seq = [l2, l1, word] + list(right)[:2]
        lp = 0.0
        for i in range(2, min(len(seq), 5)):
            lp += math.log(self.p(seq[i], seq[i - 2], seq[i - 1]))
        return lp


# --------------------------------------------------------------------------
# Corpus readers
# --------------------------------------------------------------------------
def _norm_sentence(words):
    out = []
    for w in words:
        for part in w.split("_"):                # CESS-ESP multiword units
            p = part.lower().replace("’", "'")
            if ALPHA_RE.match(p):
                out.append(p)
            elif p and p[0].isdigit():
                out.append("<num>")
    return out


def _english_sentences():
    from nltk.corpus import brown, reuters
    for s in brown.sents():
        yield _norm_sentence(s)
    for s in reuters.sents():
        yield _norm_sentence(s)


def _spanish_sentences():
    from nltk.corpus import cess_esp
    for s in cess_esp.sents():
        yield _norm_sentence(s)


def _read_list(name):
    path = os.path.join(DATA_DIR, name)
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as fh:
        return [ln.strip() for ln in fh if ln.strip() and not ln.startswith("#")]


# --------------------------------------------------------------------------
# Language resources
# --------------------------------------------------------------------------
class LanguageResources:
    """Dictionary, priors, phonetic index and LM for one language."""

    def __init__(self, lang="en"):
        self.lang = lang
        self.lexicon = set()          # words accepted as correctly spelled
        self.suggestable = set()      # words allowed as correction candidates
        self.proper_nouns = {}        # lowercase -> canonical capitalised form
        self.phonetic_index = defaultdict(set)
        self.by_length = defaultdict(set)
        self.lm = None

    # ---- building ---------------------------------------------------------
    def build(self):
        if self.lang == "en":
            sents = list(_english_sentences())
            from nltk.corpus import words as nltk_words, names, brown, reuters
            base = {w.lower() for w in nltk_words.words() if w.isalpha()}
            zipf_min, top_n = 3.5, 100000
            raw_tokens = list(brown.words()) + list(reuters.words())
            first_names = set(names.words())
        else:
            sents = list(_spanish_sentences())
            base = set()
            zipf_min, top_n = 3.0, 60000
            from nltk.corpus import cess_esp
            raw_tokens = [p for w in cess_esp.words() for p in w.split("_")]
            first_names = set()

        corpus_counts = Counter(w for s in sents for w in s)
        lex = set(base)
        # corpus words need some support: the Reuters/Brown corpora contain a few
        # genuine typos ("recieve" x4), so rare forms must also be frequent on
        # the web (wordfreq) to be accepted.
        lex |= {w for w, c in corpus_counts.items()
                if w != "<num>" and c >= 3 and (c >= 10 or zipf_frequency(w, self.lang) >= 3.0)}
        lex |= {w for w in top_n_list(self.lang, top_n)
                if ALPHA_RE.match(w) and zipf_frequency(w, self.lang) >= zipf_min}
        self.lexicon = lex

        # Candidates: must be attested in a corpus or reasonably frequent, so
        # obscure dictionary entries ("teth", "wame") are not suggested.
        self.suggestable = {w for w in lex
                            if corpus_counts.get(w, 0) >= 2 or zipf_frequency(w, self.lang) >= 2.0}
        self.suggestable |= {w for w in "ai"}

        # Proper-noun gazetteer: words capitalised in >= 90% of mid-sentence uses.
        cap, low = Counter(), Counter()
        for w in raw_tokens:
            if w[:1].isupper() and w[1:].islower():
                cap[w] += 1
            elif w.islower():
                low[w] += 1
        for w, c in cap.items():
            if c >= 3 and c >= 9 * low.get(w.lower(), 0):
                self.proper_nouns[w.lower()] = w
        for n in first_names:
            self.proper_nouns.setdefault(n.lower(), n)
        for w in _read_list("proper_nouns_extra.txt"):
            self.proper_nouns[w.lower()] = w

        for w in self.suggestable:
            self.phonetic_index[phonetic_key(w)].add(w)
            self.by_length[len(w)].add(w)

        self.lm = KneserNeyLM(self.lang).train(sents)
        return self

    # ---- queries ----------------------------------------------------------
    def zipf(self, w):
        return zipf_frequency(w, self.lang)

    def in_lexicon(self, w: str) -> bool:
        w = w.lower().replace("’", "'")
        if w in self.lexicon:
            return True
        if "-" in w:                                   # hyphenated compound
            return all(part and self.in_lexicon(part) for part in w.split("-"))
        # possessives and regular inflections of known stems
        if w.endswith("'s") and w[:-2] in self.lexicon:
            return True
        if self.lang == "en":
            for suf, rep in (("s", ""), ("es", ""), ("ies", "y"), ("ed", ""), ("ed", "e"),
                             ("ing", ""), ("ing", "e"), ("ly", ""), ("ness", ""),
                             ("ment", ""), ("er", ""), ("ers", "")):
                if w.endswith(suf) and len(w) - len(suf) >= 3 and (w[: -len(suf)] + rep) in self.lexicon:
                    return True
        return False


_CACHE = {}


def load_resources(lang="en", rebuild=False) -> LanguageResources:
    """Load (or build and cache) resources for a language."""
    if lang in _CACHE and not rebuild:
        return _CACHE[lang]
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, f"resources_{lang}_v{CACHE_VERSION}.pkl")
    if os.path.exists(path) and not rebuild:
        with open(path, "rb") as fh:
            res = pickle.load(fh)
    else:
        print(f"[resources] building {lang} resources (first run only, ~1 min)...")
        res = LanguageResources(lang).build()
        with open(path, "wb") as fh:
            pickle.dump(res, fh, protocol=pickle.HIGHEST_PROTOCOL)
    _CACHE[lang] = res
    return res
