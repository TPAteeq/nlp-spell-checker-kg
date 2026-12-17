"""Task B checkers.

Strategy 1  MultilingualSpellChecker
    The Task A checker (lexical similarity + contextual relevance) extended to
    English + Spanish: bilingual dictionary, token-level language
    identification, candidate generation in both languages and a per-language
    Kneser-Ney context model. No structured knowledge.

Strategy 2  KGSpellChecker
    Strategy 1 + a healthcare knowledge graph used in four ways:
    (a) preservation   : tokens/n-grams that match a KG label, alias or
                         abbreviation in any language are not corrected
                         (unless (d) finds an entity confusion);
    (b) candidates     : single-token KG labels within weighted edit
                         distance 2.5 are added to the candidate set;
    (c) ranking        : every candidate that is (or completes) a KG mention
                         gets  + kappa * relatedness(entity, context entities)
                         + nu * [candidate is a KG entity], where relatedness
                         is 1 for a direct relation and 0.5 for a 2-hop path to
                         an entity already linked in the sentence;
    (d) entity confusion: a correctly spelled KG entity with no relation to its
                         context competes against lexically similar KG entities
                         that are related (e.g. "ileum" in a pelvic-fracture
                         sentence -> "ilium").
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from speller.checker import IntelligentSpellChecker, Issue, match_case  # noqa: E402
from speller.edit_distance import weighted_distance  # noqa: E402
from speller.resources import load_resources  # noqa: E402
from kg.knowledge_graph import load_kg, norm  # noqa: E402

LANGS = ("en", "es")


class MultilingualSpellChecker(IntelligentSpellChecker):
    """Strategy 1: lexical + contextual correction for English + Spanish."""

    EXTRA = dict(lang_switch_penalty=1.0)

    def __init__(self, **params):
        super().__init__("en", **{**self.EXTRA, **params})
        self.resources = {lg: load_resources(lg) for lg in LANGS}
        self.alphabet = "abcdefghijklmnopqrstuvwxyz'áéíóúñü"
        self._cur_lang = "en"
        self.token_lang = {}
        self.sent_lang = {}

    # ---- language identification -------------------------------------
    def _valid_in(self, w):
        lw = w.lower()
        return {lg for lg, r in self.resources.items() if r.in_lexicon(lw)}

    def begin_text(self, tokens):
        words = [t for t in tokens if t.is_word]
        votes = {}
        for t in words:
            langs = self._valid_in(t.text)
            if any(ch in t.text.lower() for ch in "áéíóúñ¿¡"):
                langs = {"es"}
            v = votes.setdefault(t.sent_id, {"en": 0, "es": 0})
            if len(langs) == 1:
                v[next(iter(langs))] += 1
        self.sent_lang = {s: ("es" if v["es"] > v["en"] else "en") for s, v in votes.items()}
        # token level: unambiguous dictionary membership, else local majority
        self.token_lang = {}
        for t in words:
            langs = self._valid_in(t.text)
            if any(ch in t.text.lower() for ch in "áéíóúñ"):
                langs = {"es"}
            if len(langs) == 1:
                self.token_lang[t.index] = next(iter(langs))
        for k, t in enumerate(words):
            if t.index in self.token_lang:
                continue
            window = [self.token_lang.get(x.index) for x in words[max(0, k - 2): k + 3]
                      if x.sent_id == t.sent_id and x.index in self.token_lang]
            if window and window.count("es") != window.count("en"):
                self.token_lang[t.index] = max(("en", "es"), key=window.count)
            else:
                self.token_lang[t.index] = self.sent_lang.get(t.sent_id, "en")

    def begin_token(self, tokens, tok, ctx_words):
        self._cur_lang = self.token_lang.get(tok.index, "en")

    # ---- resource hooks -------------------------------------------------
    def candidate_resources(self):
        first = self._cur_lang
        return [(first, self.resources[first])] + [(lg, self.resources[lg]) for lg in LANGS if lg != first]

    def _generate_candidates(self, w, limit_distance=2.0):
        # one pass over both languages; sources carry "[en]" / "[es]" tags
        return IntelligentSpellChecker._generate_candidates(self, w, limit_distance,
                                                           resources=self.candidate_resources())

    def generate_candidates(self, w, limit_distance=2.0):
        key = (w, limit_distance, self._cur_lang)
        if key not in self._cand_cache:
            self._cand_cache[key] = self._generate_candidates(w, limit_distance)
        return self._cand_cache[key]

    def lm_for_context(self):
        return self.resources[self._cur_lang].lm

    def context_lang(self):
        return self._cur_lang

    def zipf(self, w):
        return max(r.zipf(w) for r in self.resources.values())

    def in_lexicon(self, w):
        return any(r.in_lexicon(w) for r in self.resources.values())

    def is_proper_noun(self, lw):
        return any(lw in r.proper_nouns for r in self.resources.values())

    # ---- scoring --------------------------------------------------------
    def candidate_langs(self, c):
        langs = {s.rsplit("[", 1)[1].rstrip("]") for s in c.sources if "[" in s}
        if "alias" in langs:                 # brand names / abbreviations: language independent
            langs = (langs - {"alias"}) | set(LANGS)
        return langs or {self._cur_lang}

    def adjust_scores(self, cands, observed, left, right):
        for c in cands:
            if "original" in c.sources:
                continue
            langs = self.candidate_langs(c)
            c.extra["languages"] = sorted(langs)
            if self._cur_lang not in langs:
                c.raw_score -= self.params["lang_switch_penalty"]

    def _handle_realword(self, t, left, right):
        if self._cur_lang != "en":
            return None          # confusion sets / real-word model are English only
        return super()._handle_realword(t, left, right)

    def check(self, text):
        r = super().check(text)
        r["token_languages"] = {str(k): v for k, v in self.token_lang.items()}
        return r


class KGSpellChecker(MultilingualSpellChecker):
    """Strategy 2: Strategy 1 + knowledge-graph-assisted ranking."""

    # kappa, nu tuned on data/dev_task_b.json (results/tuning_task_b.json)
    KG_PARAMS = dict(kappa=3.0, nu=0.0, kg_max_dist=2.5)

    def __init__(self, kg=None, **params):
        super().__init__(**{**self.KG_PARAMS, **params})
        self.kg = kg or load_kg()
        self._kg_labels = [(norm(lab), lab, nid, lang) for lab, nid, lang in self.kg.single_token_labels()]
        self.context_entities = []
        self._sent_words = []
        self._pos_in_sent = 0
        self._kg_protected = {}

    def set_kg(self, kg):
        """Swap the knowledge graph (used by the perturbation experiment)."""
        self.kg = kg
        self._kg_labels = [(norm(lab), lab, nid, lang) for lab, nid, lang in kg.single_token_labels()]
        self._cand_cache.clear()

    # ---- (a) preservation of KG mentions ---------------------------------
    def begin_text(self, tokens):
        super().begin_text(tokens)
        self._kg_protected = {}
        by_sent = {}
        for t in tokens:
            if t.is_word:
                by_sent.setdefault(t.sent_id, []).append(t)
        for sent in by_sent.values():
            for s, e, nid, lab in self.kg.link_mentions([t.text for t in sent]):
                for k in range(s, e):
                    self._kg_protected.setdefault(sent[k].index, (nid, lab))

    def protection_reason(self, tok):
        if tok.index in self._kg_protected:
            nid, lab = self._kg_protected[tok.index]
            labwords = {w.lower() for w in lab.split()}
            # linking is accent-insensitive, validity is not: an unaccented
            # form ("hipertension") that is not a dictionary word is checked
            # as a non-word so the accented KG label can be proposed.
            if tok.text.lower() in labwords or self.in_lexicon(tok.text):
                return f"knowledge-graph entity '{nid}' (label: {lab})"
            return None
        reason = super().protection_reason(tok)
        if reason == "unknown proper noun (preserved)" and self._near_kg_label(tok.text):
            return None          # capitalised near-miss of a KG entity: check it
        if reason is None and self._unknown_initial_name(tok):
            return "unknown name at sentence start (preserved)"
        return reason

    def _unknown_initial_name(self, tok):
        """Sentence-initial capitalised unknown word that is probably a name.

        Task A treats such a word as a typo if any dictionary word is within
        1.5 edits. In clinical text it is often a drug name the graph does not
        cover ("Eliquis" must not become "Liquid"), so here it is only checked
        when a dictionary word is within one full edit, or a KG label is near.
        """
        w = tok.text
        if not (tok.sent_initial and w[:1].isupper()) or self.is_valid(w) or self._near_kg_label(w):
            return False
        return not any(d <= 1.0 for _, d, _ in self.generate_candidates(w.lower()))

    def _near_kg_label(self, word, limit=1.5):
        nw = norm(word)
        return any(abs(len(nl) - len(nw)) <= 2 and weighted_distance(nw, nl) <= limit
                   for nl, _, _, _ in self._kg_labels)

    # ---- context entity linking ------------------------------------------
    def begin_token(self, tokens, tok, ctx_words):
        super().begin_token(tokens, tok, ctx_words)
        sent = [t for t in tokens if t.is_word and t.sent_id == tok.sent_id]
        self._sent_words = [ctx_words.get(t.index, t.text.lower()) for t in sent]
        self._pos_in_sent = next(k for k, t in enumerate(sent) if t.index == tok.index)
        mentions = self.kg.link_mentions(self._sent_words, skip=self._pos_in_sent)
        self.context_entities = sorted({nid for _, _, nid, _ in mentions})

    # ---- (b) KG candidates -----------------------------------------------
    def _generate_candidates(self, w, limit_distance=2.0):
        out = {c: [c, d, set(s)] for c, d, s in super()._generate_candidates(w, limit_distance)}
        nw = norm(w)
        for nl, lab, nid, lang in self._kg_labels:
            if abs(len(nl) - len(nw)) > 3 or nl == nw:
                continue
            d = weighted_distance(nw, nl)
            if d <= self.params["kg_max_dist"]:
                key = lab.lower()
                entry = out.setdefault(key, [key, d, set()])
                entry[1] = min(entry[1], d)
                entry[2].add(f"kg:{nid} [{lang}]")
        return [(c, d, sorted(s)) for c, d, s in out.values()]

    # ---- (c) KG-aware ranking --------------------------------------------
    def kg_features(self, word):
        """Entities the candidate denotes (alone or by completing a multi-word
        label with its neighbours) and their relatedness to the context."""
        words = list(self._sent_words)
        if not words:
            return [], 0.0, []
        words[self._pos_in_sent] = word
        ents = {nid for s, e, nid, _ in self.kg.link_mentions(words)
                if s <= self._pos_in_sent < e}
        best, evidence = 0.0, []
        for nid in ents:
            score, ev = self.kg.relatedness(nid, [c for c in self.context_entities if c != nid])
            if score > best:
                best, evidence = score, ev
            elif score == best and score > 0:
                evidence += ev
        return sorted(ents), best, evidence

    def adjust_scores(self, cands, observed, left, right):
        super().adjust_scores(cands, observed, left, right)
        p = self.params
        for c in cands:
            ents, rel, ev = self.kg_features(c.word)
            bonus = p["kappa"] * rel + (p["nu"] if ents else 0.0)
            c.raw_score += bonus
            c.extra.update(kg_entities=ents, kg_relatedness=rel, kg_score=round(bonus, 4),
                           kg_evidence=ev[:3])

    def check(self, text):
        r = super().check(text)                  # Strategy 1 pipeline with KG hooks
        r = self._entity_confusion_pass(text, r)
        r["kg_mentions"] = {str(k): v[0] for k, v in self._kg_protected.items()}
        return r

    def _entity_confusion_pass(self, text, result):
        """Second pass over KG-protected single-token mentions (feature d)."""
        from speller.tokenizer import tokenize
        tokens = tokenize(text)
        self.begin_text(tokens)
        ctx_words = {t.index: t.text.lower() for t in tokens if t.is_word}
        repl = {}
        for i in result["issues"]:
            if i["action"] == "correct":
                ctx_words[i["index"]] = i["suggestion"].lower()
                repl[i["index"]] = i["suggestion"]
        new_issues = []
        for t in tokens:
            if t.index not in self._kg_protected:
                continue
            nid, lab = self._kg_protected[t.index]
            if len(lab.split()) != 1 or t.text.lower() in self.user_dictionary:
                continue                      # single-token mentions only; user words are final
            left, right = self._context(tokens, t.index, ctx_words)
            self.begin_token(tokens, t, ctx_words)
            iss = self._handle_entity_confusion(t, left, right)
            if iss:
                d = iss.to_dict()
                d["context_entities"] = list(self.context_entities)
                new_issues.append(d)
                result["protected"] = [p for p in result["protected"] if p["index"] != t.index]
                if iss.action == "correct":
                    repl[t.index] = match_case(t.text, iss.suggestion)
        if new_issues:
            result["issues"] = sorted(result["issues"] + new_issues, key=lambda i: i["index"])
            result["corrected_text"] = IntelligentSpellChecker.apply(text, tokens, repl)
        return result

    def _handle_nonword(self, t, left, right):
        iss = super()._handle_nonword(t, left, right)
        if iss:
            iss.context_entities = list(self.context_entities)
        return iss

    def _handle_realword(self, t, left, right):
        iss = super()._handle_realword(t, left, right)
        if iss:
            iss.context_entities = list(self.context_entities)
        return iss

    # ---- (d) entity confusion between valid KG entities -------------------
    def _handle_entity_confusion(self, t, left, right):
        w = norm(t.text)
        alts = []
        for nl, lab, nid, lang in self._kg_labels:
            if nl != w and abs(len(nl) - len(w)) <= 2:
                d = weighted_distance(w, nl)
                if d <= 1.5:
                    alts.append((lab.lower(), d, [f"kg:{nid} [{lang}]"]))
        if not alts:
            return None
        cands = self.score_candidates(t.text.lower(), alts, left, right,
                                      original_bias=self.params["rw_bias"])
        best = cands[0]
        if "original" in best.sources or best.extra.get("kg_relatedness", 0) == 0:
            return None
        orig = next(c for c in cands if "original" in c.sources)
        if orig.extra.get("kg_relatedness", 0) >= best.extra.get("kg_relatedness", 0):
            return None
        action = "correct" if best.final_score >= self.params["tau"] else "keep"
        return Issue(t.index, t.start, t.end, t.text, "real-word", cands[: self.params["max_candidates"]],
                     match_case(t.text, best.word), action, best.final_score,
                     "Valid domain entity, but a lexically similar KG entity is related to the "
                     "context while the typed one is not (entity confusion).")
