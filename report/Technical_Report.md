---
title: "Intelligent Spell Checker with Knowledge Graph-Assisted Multilingual Correction"
subtitle: "NLP Applications – Assignment 1, Problem Statement 5 – Technical Report"
author:
  - "Group 68"
  - "Mohammed Ateequddin (2025ab05144)"
  - "Mohammed Nihal Shareef (2025aa05953)"
  - "Md Shakeeb Ashraf (2025aa05144)"
  - "Mondeddu Radhika (2025ab05301)"
---

# 1. Overview

This report covers both parts of the assignment.

For Task A I built a web spell checker with a Flask backend and an HTML/JavaScript frontend. Under the hood it is a noisy-channel ranker. A weighted Damerau-Levenshtein distance models typing errors, Metaphone keys catch spell-as-it-sounds mistakes, and a Kneser-Ney trigram model scores each candidate in its context. Separate rules stop it from "fixing" proper nouns, abbreviations and technical terms, and it leaves a word alone when no candidate is convincing.

On a held-out set of 48 sentences, I compared it with a plain dictionary + edit-distance checker. Detection F1 goes from 0.674 to 0.913, correction accuracy from 0.587 to 0.761, and the share of correct words that get wrongly changed drops from 2.6 % to 0.9 %.

For Task B I extended the checker to healthcare text in English and Spanish. I built a small knowledge graph in NetworkX: 85 entities, 106 relations of 6 types, Spanish and English labels on every entity, and 46 brand-name and abbreviation aliases. The checker uses it to protect entity mentions, to propose entity names as candidates, and to prefer candidates that are related to other entities in the sentence. It also uses it to notice when a valid entity looks like a mix-up with a similar one.

On 35 domain sentences, adding the graph raises correction accuracy from 0.182 to 0.773 and named-entity preservation from 0.931 to 1.000. A perturbation experiment shows the other side: when the graph is missing an entity or contains a wrong fact, the checker can lose a correction or damage a correct word.

Every number here comes from the scripts in `evaluation/` (`bash run_all.sh` reruns everything) and is stored in `results/`. Section 3.10 explains how the test sets were used during development, which matters for how far the Task B numbers can be trusted.

# 2. Task A: intelligent spell checker

## 2.1 Running it in the virtual lab

The whole application is Python plus a static frontend, so nothing special is needed in the lab. `README.md` has the step-by-step instructions. In short:

```
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python setup_resources.py      # NLTK corpora -> ./nltk_data
python app.py                  # http://127.0.0.1:5050
```

I tested this sequence from scratch in a clean folder (new virtual environment, no caches, no corpora), followed by the full `run_all.sh`. That test caught a missing NLTK download (`punkt`, which is needed to read the Reuters sentences), which is now fixed.

| Dependency | What it is used for |
|---|---|
| Flask | REST backend (`/api/check`, `/api/finalize`, `/api/dictionary`, `/api/kg`) |
| NLTK corpora: Brown, Reuters, Words, Names, CESS-ESP | dictionary, language-model training text, first-name list, Spanish LM |
| wordfreq | word frequencies for English and Spanish (Zipf scale) |
| jellyfish | Metaphone phonetic codes |
| NetworkX | the knowledge graph (Task B) |
| Matplotlib | plots, KG drawings, architecture diagram |

No GPU or pretrained neural model is involved. The first start builds the dictionaries, the phonetic index and the n-gram models, which takes about a minute, and caches them. After that the app starts in a couple of seconds. An English sentence takes 10–200 ms to check, and the bilingual KG mode takes about a second.

### Run on BITS Prayogshala

The project was also run on the BITS Prayogshala virtual lab on 18 December 2026. The steps were: clone the GitHub repository, install the requirements, then run `run_all.sh` and the web app. Nine screenshots are in `screenshots/virtual_lab/`. I cropped off the browser's address bar because it showed the lab session token.

The Task A numbers in the lab match the ones in this report exactly: F1 0.913, correction accuracy 0.761 and FCR 0.009 for the intelligent checker, from the same 2,916-configuration dev-set search. The lab run used the code from before the Task B fixes in Section 3.11, so its Task B and perturbation output (screenshots 06 and 09) shows the earlier κ = 4, ν = 0.5 scores. Section 3 uses the final code.

![The web app running in the Prayogshala lab (Task A mode).](../screenshots/virtual_lab/01_app_task_a.jpg)

![Lab terminal: the server prints the original text, the corrected text and each user decision.](../screenshots/virtual_lab/04_terminal_user_decisions.jpg)

![Lab terminal: Task A evaluation, with the same numbers as Section 2.5.](../screenshots/virtual_lab/05_task_a_evaluation.jpg)

## 2.2 How a word gets checked

The tokenizer keeps character offsets for every token. This lets the UI highlight errors in place and apply corrections without touching spacing or punctuation. It also splits sentences, ignoring the period in titles such as *Dr.* and *Ms.*

Next comes a protection step, because a lot of what a naive checker "corrects" was never wrong. These tokens are never corrected:

- numbers, URLs and e-mail addresses;
- all-caps acronyms such as *BERT* and *GPU*, plus a short abbreviation list;
- mixed-case technical names such as *PyTorch* and *spaCy*;
- words in a small domain lexicon (*tokenizer*, *embeddings*, *microservice*);
- known proper nouns. These come from three sources: words that are capitalised in at least 90 % of their uses in Brown and Reuters, the NLTK first-name list, and a short list of days, months and places.

A capitalised word in the middle of a sentence that is not in the dictionary is treated as a name and kept (*Ramanujan*, *Okonkwo*). The exception is a word that is a near miss of a known proper noun. If the weighted distance is at most 1.5, or at most 2.5 when the Metaphone codes match, it is flagged instead: *Febuary* becomes *February*.

Detection covers two kinds of error:

- **Non-word errors.** The word is not in the dictionary, even after stripping regular endings (*-s*, *-ed*, *-ing*, *-ly*, possessive *'s*).
- **Real-word errors.** The word is valid, but something else fits the context much better. Alternatives come from 39 confusion sets in the style of Golding and Roth (1999), such as *their/there/they're*, *piece/peace* and *desert/dessert*, and from frequent words one edit away. The typed word competes against these alternatives with a small prior bonus. This is the noisy-channel set-up of Mays, Damerau and Mercer (1991): unless the context clearly favours a change, the writer probably meant what they typed.

Candidates come from four places:

- every dictionary word within Damerau-Levenshtein distance 2, covering insertions, deletions, substitutions and transpositions (Norvig-style enumeration, filtered by the dictionary);
- words with the same Metaphone code within weighted distance 2.5 (*fone* → *phone*);
- domain-lexicon terms;
- confusion-set members.

Each candidate keeps a record of the edits that explain it, and the UI shows them, for example "transposition eh→he" or "deletion: missing 'r'".

After ranking (Section 2.3), the top candidate is applied only if its posterior probability reaches a threshold τ. Below that, the word stays highlighted, the original is kept, and the user picks from the ranked list.

### The dictionary

The dictionary combines three sources:

- the NLTK *words* list (235k entries);
- the Brown + Reuters vocabulary;
- very frequent modern words from wordfreq (Zipf ≥ 3.5, e.g. *online*, *website*).

The corpus vocabulary needed a filter, because both corpora contain real typos: Reuters has *recieve* four times. A corpus word is accepted only if it occurs at least 3 times and is also either common on the web (Zipf ≥ 3) or occurs at least 10 times.

I could not use wordfreq alone as the dictionary for the same reason. Common misspellings are frequent on the web: *teh* has Zipf 3.04 and *definately* 2.87. Suggestions have a separate, stricter list (attested in a corpus or Zipf ≥ 2), so obscure dictionary entries like *teth* are never proposed.

## 2.3 Ranking, and why these techniques

Every candidate *c* for a typed word *x* gets a log-linear noisy-channel score:

$$\text{score}(c) = -\beta\, d_w(x,c) + \gamma\,[\text{mph}(x)=\text{mph}(c)] + \lambda \log P_{LM}(\text{context}\mid c) + \mu \log P(c)$$

A softmax over the candidate set turns the scores into posterior probabilities. That posterior is the "final score" shown in the UI and the confidence used for the keep-or-correct decision.

**Error model.** Plain Levenshtein charges the same for every edit, but people don't mistype uniformly (Kernighan, Church and Gale, 1990; Brill and Moore, 2000). I used these weights:

| Edit | Cost |
|---|---|
| substitution with a neighbouring key | 0.5 |
| vowel for vowel | 0.7 |
| accent only (*o* / *ó*) | 0.3 |
| inserting or dropping a doubled letter | 0.5 |
| swapping two adjacent letters | 0.7 |
| anything else | 1.0 |

With these weights *teh → the*, *recieve → receive* and *occured → occurred* each cost 0.7 or less, while unrelated words cost far more. The UI shows lexical similarity as 1 − d_w / (length of the longer word).

**Phonetic match.** A shared Metaphone code (Philips, 1990) earns a small fixed bonus (γ = 0.5). It helps with spell-as-it-sounds errors without overriding everything else.

**Context.** The context model is an interpolated Kneser-Ney trigram model trained on Brown and Reuters (2.3M tokens), with a wordfreq unigram floor for words the corpora never saw. A Kneser-Ney variant came out best in Chen and Goodman's (1999) comparison of smoothing methods. To score a candidate, I take every trigram that contains it within a window of two words on each side, so both left and right context count. The UI turns these log-probabilities into a "context relevance" share across the candidates.

I chose an n-gram model over a masked language model on purpose. It needs no GPU, it trains in a minute, and every number it produces can be shown and explained in the UI, which a transformer score can't really be. It is also the classic model for real-word correction (Mays et al., 1991). The cost is a short window and a small, dated training corpus. Both show up in the failure cases, and Section 4 suggests swapping in a masked LM.

**Frequency prior.** The prior μ·log P(c) uses wordfreq frequencies.

**Choosing the parameters.** I tuned the parameters by grid search over 2,916 combinations, using a separate 32-sentence development set (`data/dev_task_a.json`), never the test set. The objective was "errors corrected − 1.5 × correct words changed + 0.25 × (TP − FP)". It punishes damaging correct text more than missing an error, because silent damage is worse for a user than a leftover typo. The winner (`results/tuning_task_a.json`) was a clear first: objective 32.5 against 31.5 for the runner-up.

| Parameter | Value |
|---|---|
| β (error model weight) | 3.0 |
| λ (context weight) | 0.5 |
| μ (frequency prior weight) | 0 |
| γ (phonetic bonus, set by hand) | 0.5 |
| prior bonus for keeping the typed word (real-word check) | 1.0 |
| cost of a confusion-set alternative | 0 |
| extra cost of an edit-distance real-word alternative | 0.5 |
| τ (confidence threshold) | 0.35 |

Two things stand out. First, μ ended at 0. The trigram model already carries frequency information, so a separate prior only double-counts it. Second, β/λ = 6, so spelling evidence dominates and context mostly breaks ties between close candidates. That ratio explains several of the failures in Section 2.6.

## 2.4 Web interface

The UI is one page (`templates/index.html`, `static/app.js`). You type or paste several sentences and pick a mode: the intelligent checker, the baseline, or the two Task B strategies.

Detected errors are underlined in place:

- red for non-words;
- orange for real-word errors;
- purple for misspelled proper nouns;
- dashed when the checker wasn't confident and kept the original;
- dotted green for protected terms, with the reason in a tooltip.

Clicking a word opens its ranked candidates. Each row shows lexical similarity, phonetic match, context relevance with the raw log-probability, frequency, the KG score (Task B), the final posterior, and the edits and sources behind the candidate.

From there you can accept the suggestion, reject it, click any other row to use that candidate instead, or add the word to your own dictionary. The original and corrected text sit side by side, and the corrected view follows your decisions. The backend prints the original text, the corrected text and the top candidates with scores to the terminal for every request. "Send final text to server" prints the version you approved.

![Real-word correction *exited → excited* in the web UI. The two scores (0.489 vs 0.487) show how close the call was.](../screenshots/02_task_a_realword_detail.png)

All screenshots are in `screenshots/`:

| File | Shows |
|---|---|
| `01` | the full workflow |
| `02` | the real-word candidate table |
| `03` | the baseline on the same text, turning *PyTorch* into *Porch* |
| `04` | a user choosing *head* for *hed* after the checker declined to guess |
| `05` | Task A failure cases |
| `06` | Task B, Strategy 1 |
| `07` | Task B, Strategy 2 with KG evidence |
| `08` | Task B, KG failure cases |

## 2.5 Evaluation

### Data

The test set (`data/eval_task_a.{json,csv}`) has 48 sentences, 8 in each of the six required categories:

- non-word errors;
- real-word errors;
- multiple errors in one sentence;
- ambiguous candidates;
- proper nouns and domain terms;
- correct sentences.

Together they contain 46 labelled errors. Each record has the original sentence, the expected sentence, the language and the category. The token-level labels come from aligning the two sentences automatically, and a script refuses to save any pair that doesn't align.

### Baseline

The baseline (`speller/baseline.py`) is the classic approach. A word is wrong if its lowercase form is not in the dictionary. The candidates are dictionary words one edit away, or two edits if there are none at one. The most frequent candidate always wins and is always applied. It shares the dictionary and frequency list with my checker, so the differences come from what I added, not from better resources.

### Metrics

All metrics are computed over word tokens. G is the set of gold error positions, F the positions the system flags, C the positions it changes, and N the positions that were already correct.

| Metric | Definition |
|---|---|
| detection precision | \|F ∩ G\| / \|F\| |
| detection recall | \|F ∩ G\| / \|G\| |
| detection F1 | 2PR / (P + R) |
| correction accuracy | errors whose output is exactly the expected word, divided by \|G\| |
| false correction rate (FCR) | \|C ∩ N\| / \|N\|, the share of correct words the system changed |
| sentence accuracy | sentences whose whole output matches the expected sentence |

A word the checker flags but deliberately leaves alone counts as detected but not corrected.

### Results

There are 46 errors and 341 correct words in the test set.

| System | Precision | Recall | F1 | Correction acc. | FCR | Sentence acc. |
|---|---|---|---|---|---|---|
| Baseline | 0.653 | 0.696 | 0.674 | 0.587 (27/46) | 0.026 (9/341) | 0.542 |
| Intelligent | 0.913 | 0.913 | 0.913 | 0.761 (35/46) | 0.009 (3/341) | 0.708 |

By category (baseline → intelligent):

| Category | Correction acc. | FCR | Detection F1 |
|---|---|---|---|
| non-word | 1.00 → 0.88 | 0 → 0 | 1.00 → 1.00 |
| real-word | 0.00 → 0.75 | 0.020 → 0.020 | 0.00 → 0.80 |
| multiple errors | 0.65 → 0.85 | 0 → 0 | 0.86 → 0.97 |
| ambiguous | 0.50 → 0.50 | 0 → 0 | 0.93 → 1.00 |
| proper nouns / domain | 1.00 → 0.50 | 0.111 → 0 | 0.20 → 0.50 |
| correct sentences | – | 0 → 0.027 | – |

![Task A metrics](../results/task_a_metrics.png)

The biggest gain is on real-word errors. The baseline can't see them at all: *a peace of cake*, *their going*, *it's tail*, *we where very happy*. The context model catches 6 of 8 and fixes all 6.

Proper nouns and technical terms show the second big difference. The baseline mangles them: *PyTorch → Porch*, *NetworkX → Network*, *Satya Nadella → Saya Della*, *chatbot → chabot*, *backend → backed*. The protection rules prevent all of those, and the false-correction rate in that category falls from 11 % to zero.

It isn't free, though. The baseline actually does better on plain non-words (1.00 against 0.88), because frequency alone happens to pick *restaurant*. My checker also makes three false changes of its own (*wagged*, *They're*, *than*). All of these are in the failure analysis below.

## 2.6 Failure analysis (Task A)

**F1: wrong candidate from the error model.** *The **restaraunt** was closed* became *restraint* (0.71) instead of *restaurant* (0.29). Reaching *restaurant* needs two edits (d_w = 2.0), while *restraint* needs fewer (1.5). The language model does prefer *restaurant* (log p −25.3 vs −26.5), but with β/λ = 6 a 0.5 gap in edit cost outweighs a 1.2-nat context advantage. An error model learned from real misspellings (Brill and Moore, 2000) would know that *-araunt* is a common way to misspell *-aurant* and price it lower.

**F2: the context model sides with the wrong word.** *He **cought** the ball* became *fought* (0.68) instead of *caught* (0.25).

- *c → f* is a neighbouring-key substitution (0.5), cheaper than the vowel swap *o → a* (0.7).
- The trigram model also prefers *fought* (−15.6 vs −17.4). *ball* is inside the two-word window, but "caught the ball" occurs only once in Brown + Reuters, and I prune trigrams seen once, so the model never sees that cue. The whole gap comes from one factor, P(*the* | *he fought*) against P(*the* | *he caught*) (log −0.9 vs −2.7): "he fought the …" is a common pattern in news text.

Two related cases:

- *The **hous** on the corner was sold* became *boys* (0.50 vs 0.34). The word that gives it away, *sold*, is outside the window.
- *The **wnd** was blowing* became *and* (0.44 vs 0.28 for *wind*). *and* is closer in edits and enormously frequent.

A masked language model that sees the whole sentence would very likely handle these, though I didn't test that.

**F3: false real-word corrections.** *They're planning* became *Their planning*, and *rather walk than wait* became *rather walk then wait*. The first is a training-data artefact. Reuters splits contractions into pieces (*they ' re*), so *they're* appears only 65 times in the model's data while the fragment *re* appears 241 times, and P(planning | their) ends up higher. The second involves *rather … than*, a construction that spans more words than a trigram window can see. Tuning set the real-word prior bonus to only 1.0 so that real errors get caught, and the price is that the LM's biases sometimes win.

**F4: an inflection the dictionary doesn't know.** *The dog **wagged** its tail* became *waged*. The rules that accept inflected forms strip *-ed*, but they don't undo consonant doubling (*wag → wagged*). So *wagged* looks like a non-word, and *waged* (0.37) just clears τ = 0.35. I found this on the test set and left it unfixed so the test numbers stay honest. The fix is a doubling rule in `in_lexicon`.

**F5: errors that aren't spelling errors.** *We should **of** finished* is missed. Turning *of* into *have* isn't an edit-distance change, and *of/have* isn't a confusion set. This is a grammar error that happens to sound like the right phrase.

**F6: a proper noun too far from the gazetteer.** *scheduled for **Wensday*** is missed. The Metaphone codes differ (WNST vs WTNST) and the distance is 2.0, above the 1.5 limit. So the capitalised unknown word is treated as a name and protected. The baseline lowercases everything and fixes it, but the same habit costs it nine false corrections elsewhere.

**F7: low confidence, so the word is kept.** *hurt her **hed*** is flagged but not changed. *head*, *had* and *bed* all score around 0.19 and none reaches τ, so the original stays and the user decides. That is the behaviour the assignment asks for when evidence is weak, but on a test set it costs a point of correction accuracy.

# 3. Task B: knowledge-graph-assisted multilingual correction

## 3.1 Domain and language

I picked **healthcare**. A misspelled drug name is a safety problem rather than a cosmetic one. Look-alike and sound-alike drug names are a known cause of medication errors; the Institute for Safe Medication Practices keeps a list of them. Clinical notes are also full of the things general spell checkers handle badly:

- abbreviations (*HTN*, *MI*, *AFib*);
- brand and generic names for the same drug (*Tylenol* = *acetaminophen* = *paracetamol*);
- anatomy words where one letter changes the body part (*ileum* is in the gut, *ilium* is in the pelvis).

Lai et al. (2015) describe the same problems in clinical free text.

The second language is **Spanish**. It's widely used in patient communication, it shares the Latin alphabet (so edit distance still means something across the two languages), and people often drop its accents when typing (*hipertension* for *hipertensión*). Mixed English/Spanish notes are realistic, so I included those as well.

## 3.2 Dataset

`data/eval_task_b.{json,csv}` has 35 sentences with 22 labelled errors and 61 tokens that must not be changed. Each record has the original and expected sentence, a language label (en, es, or en-es), the category, whether its entities are in the graph, and the list of tokens to preserve.

| Category | n | Example |
|---|---|---|
| misspelled domain terms | 5 | *diagnosed with pnuemonia* |
| misspelled names with several plausible fixes | 6 | *Celebex* (Celebrex? Celexa? Cerebyx?), *Lamictel* (Lamictal or Lamisil) |
| meaning depends on context | 4 | *fracture of the ileum* (should be ilium), *enlarged prostrate* |
| aliases and abbreviations | 5 | *HTN … lisinopril*, *Tylenol … acetaminophen … paracetamol*, *Acetaminophin* |
| English + Spanish | 6 | *The paciente has fiebre and dolor de cabeza* |
| correct domain / Spanish sentences | 4 | *El omeprazol alivia la acidez y el reflujo* |
| entities not in the graph | 5 | *Jardiance*, *Ozempic*, *Keytrudda*, *Dapagliflozin*, *rituximab* |

A separate 13-sentence development set (`data/dev_task_b.json`) was used only to tune the two graph weights.

## 3.3 What goes wrong with the Task A checker

Run unchanged on this data, the Task A checker gets a correction accuracy of 0.136, changes 6 % of correct words, and preserves only 82 % of entity tokens. Its mistakes fall into four groups.

**It turns Spanish into English.** Examples:

- *paciente → patients*
- *fiebre → fibre*
- *dolor → color*
- *cabeza → camera*
- *alivia → alicia*
- *reflujo → reflux*
- *Se recomienda* becomes *He recommends*

**It can't fix drug names.** *Celebex*, *Lamictel*, *Hydroxizine* and *Acetaminophin* aren't in a general dictionary. Either they get kept as unknown names or no candidate comes close.

**It breaks real medical words.** *warfarin* becomes *warfare*, and *glycemic* becomes *glycerin*.

**It has no sense of meaning.** Nothing tells it that *ileum* is odd in a sentence about a pelvic fracture.

Strategy 1 is the same mechanism with a Spanish dictionary, token-level language identification and a Spanish Kneser-Ney model trained on CESS-ESP. It fixes most of the Spanish damage (protected-term preservation 0.934). It still can't handle the entities: correction accuracy is only 0.182. *Celebex* becomes *Celebre*, *reflujo* becomes *reflejo*, *amoxicilin* is left as is, and *wheezng* becomes *wheeling*.

## 3.4 The knowledge graph

The graph is defined in `kg/build_kg.py` and saved as `data/kg/healthcare_kg.{json,graphml,png}` (a NetworkX `MultiDiGraph`).

| Part | Contents |
|---|---|
| entities | 85: 24 drugs, 8 drug classes, 19 diseases, 14 symptoms, 13 body parts, 7 tests |
| relations | 106 of 6 types: TREATS (38), SYMPTOM_OF (21), AFFECTS (20), IS_A (16), DIAGNOSED_BY (9), PART_OF (2) |
| labels | an English and a Spanish label on every entity, 46 aliases, 272 indexed surface forms |

The aliases are brand names and abbreviations that don't belong to either language.

I wrote the graph from general clinical knowledge: common medicines, chronic conditions, symptoms, anatomy and tests, plus the well-known look-alike drug pairs. I did not build it around the test sentences. Many entities never appear in the test set (azithromycin, sumatriptan, insulin, colonoscopy, …). Several test entities are left out on purpose (Jardiance, Ozempic, Keytruda, dapagliflozin, rituximab). I did not change the graph after seeing results.

![Part of the graph around the look-alike drugs](figures/kg_lookalike_drugs.png)

## 3.5 How the graph is used (Strategy 2)

`KGSpellChecker` in `kg/kg_checker.py` adds four things on top of Strategy 1.

**(a) Linking and protection.** A longest-match linker scans every span of up to four words against all labels and aliases in both languages, ignoring case and accents. Words inside a matched mention are protected, for example *reflujo*, *fiebre*, *HTN*, *AFib*, *Crohn's disease* and *x-ray*.

Matching ignores accents, but correctness doesn't. *hipertension* links to the entity *hipertensión*, yet it is still checked as a misspelling, so the accented form can be offered.

**(b) Graph labels as candidates.** Any one-word label or alias within weighted distance 2.5 of the typed word becomes a candidate, in either language. This is the only route to *Celebrex*, *Lamictal*, *hydroxyzine* or *Ventolin*, since none of them is in the general dictionary.

A capitalised unknown word close to a graph label (distance ≤ 1.5) is checked as a probable misspelled drug rather than kept as a name.

The first word of a sentence needs extra care, because its capital letter proves nothing. Task A treats an unknown first word as a typo if any dictionary word is within 1.5 edits. On the development set that turned the drug *Eliquis* into *Liquid* with a posterior of 0.98. Strategy 2 therefore only checks such a word when a dictionary word is within one full edit or a graph label is near. Otherwise it keeps the word as a name.

**(c) Ranking by relationships.** The other words in the sentence are linked to entities first. For each candidate, the checker works out which entity it would be, either on its own or by completing a multi-word label with its neighbours: *cabesa → cabeza* completes *dolor de cabeza*, which is the entity *headache*. The score then becomes:

$$\text{score}_{KG}(c) = \text{score}(c) + \kappa \cdot \text{rel}(e_c, E_{ctx}) + \nu \cdot [c \in KG]$$

Here rel is 1 when the candidate's entity is directly related to an entity in the sentence, 0.5 for a two-step path, and 0 otherwise. The path itself, e.g. `celecoxib -TREATS-> arthritis`, is kept as evidence and shown in the UI.

**(d) Entity mix-ups.** A correctly spelled entity with no link to anything in its sentence competes against similar-looking entities (d_w ≤ 1.5) that are linked. This works like the real-word check. It is how *ilium* in a Crohn's-disease sentence gets changed to *ileum*.

**Weights.** I tuned κ and ν on the development set only (`results/tuning_task_b.json`). Every setting with κ ≥ 3 reaches the best objective value, whatever ν is. I took the smallest, κ = 3 with ν = 0, so being in the graph earns nothing by itself and only an actual relation counts. With β = 3, one direct relation (+3) is worth exactly one full edit.

## 3.6 Results: Strategy 1 vs Strategy 2

Both strategies ran on the same 35 sentences (`results/task_b_summary.json`, `task_b_details.json`, `task_b_per_sentence.csv`). Correction accuracy and FCR are defined as in Task A. Two preservation rates are reported:

- **Named-entity preservation** is the share of correctly written clinical entities (drugs, diseases, anatomy, tests) that came through unchanged. There are 29 in this set.
- **Protected-term preservation** is the same idea for the wider list of 61 entity, domain and Spanish tokens.

The other 19 labelled entities are misspelled or mixed up in the input. They are scored by **entity correction**, the share restored to the expected form, because changing *Celebex* to *Celebrex* is the goal and not a lost entity.

| System | Correction acc. | FCR | NE preservation | Entity correction | Protected terms | Detection P / R / F1 | Sentence acc. |
|---|---|---|---|---|---|---|---|
| Task A checker, unchanged | 0.136 (3/22) | 0.060 | 0.931 (27/29) | 0.158 (3/19) | 0.820 (50/61) | 0.257 / 0.409 / 0.316 | 0.314 |
| Strategy 1 (lexical + context, EN+ES) | 0.182 (4/22) | 0.016 | 0.931 (27/29) | 0.211 (4/19) | 0.934 (57/61) | 0.455 / 0.455 / 0.455 | 0.400 |
| Strategy 2 (+ knowledge graph) | 0.773 (17/22) | 0.004 | 1.000 (29/29) | 0.789 (15/19) | 0.984 (60/61) | 0.900 / 0.818 / 0.857 | 0.829 |

| Category | Correction acc. S1 → S2 | Protected-term preservation S1 → S2 |
|---|---|---|
| domain terms | 0.60 → 1.00 | 1.00 → 1.00 |
| names with several candidates | 0.00 → 1.00 | 1.00 → 1.00 |
| aliases / abbreviations | 0.00 → 1.00 | 0.90 → 1.00 |
| English + Spanish | 0.25 → 0.75 | 1.00 → 1.00 |
| meaning depends on context | 0.00 → 0.25 | 0.86 → 1.00 |
| correct sentences | – | 0.89 → 1.00 |
| not in the graph | 0.00 → 0.00 | 0.86 → 0.86 |

![Task B metrics](../results/task_b_metrics.png)

![Strategy 2 in the UI: *Celebrex* wins because the sentence mentions arthritis. The accent on *hipertensión* is restored, and *cabesa* is fixed by completing *dolor de cabeza*.](../screenshots/07_task_b_strategy2_kg.png)

`results/task_b_details.json` records each decision for every sentence:

- the errors found;
- all candidates, with lexical similarity, context score and log-probability;
- the graph entities and relations retrieved, with the KG score and evidence path;
- the final posterior, the recommendation and the expected answer.

A few examples:

| Sentence | Strategy | Top candidates: posterior (lexical sim., context, KG score) | Linked entities / evidence | Result |
|---|---|---|---|---|
| *Celebex was prescribed for her knee arthritis* | S1 | celebre 0.54 (0.79, 0.73, –); celebra 0.31 (0.79, 0.24, –) | – | *Celebre*, wrong |
| | S2 | celebrex 0.991 (0.88, 0.16, 3.0); celebre 0.005; cerebyx 0.000 (0.71, 0.00, 0.0) | arthritis, joints; `celecoxib -TREATS-> arthritis` | *Celebrex*, right |
| *Patient reports dolor de cabesa* | S1 | caves 0.27; cabeza 0.20; cubes 0.19 | – | kept *cabesa*, wrong |
| | S2 | cabeza 0.53 (KG 1.5, completes *dolor de cabeza*); caves 0.16 | pain (*dolor*); `paracetamol -TREATS-> headache`, `paracetamol -TREATS-> pain` | *cabeza*, right |
| *El omeprazol alivia la acidez y el reflujo* | S1 | reflejo 0.75 | – | *reflejo*, wrong |
| | S2 | *reflujo* protected (Spanish label of `gerd`) | – | unchanged, right |
| *Prescribed amoxicilina for neumonia* | S2 | pneumonia 0.98 (0.89, 1.00, 3.0); neumonía 0.02 (0.96, 0.00, 3.0) | amoxicillin, fever | *pneumonia*, counted wrong |

## 3.7 Perturbation experiment

I ran nine perturbations on eight test cases (`evaluation/perturbation.py`, `results/task_b_perturbation.{json,md}`). Each one removes or corrupts a piece of the graph, and the ranking is compared before and after.

| Case | Change to the graph | Before → after (top candidate, posterior) | Outcome |
|---|---|---|---|
| B06 *Celebex* | remove `celecoxib TREATS arthritis` | Celebrex 0.991 (KG 3.0) → 0.961 (KG 1.5, via *joint pain*) | still right |
| B07 *Celexia* | remove `citalopram TREATS depression` | Celexa 0.972 (KG 3.0) → 0.629 (KG 0.0); *Celia* rises to 0.24 | still right, much less sure |
| B08 *Lamictel* | remove `lamotrigine TREATS epilepsy` and add a false `terbinafine TREATS epilepsy` | Lamictal 1.00 → 1.00 | unchanged: *Lamisil* is too far in spelling to be a candidate |
| B19 *Acetaminophin* | remove the alias *acetaminophen* | Acetaminophen 1.00 → kept as an unknown name | now wrong |
| B22 *cabesa* | remove the Spanish label *dolor de cabeza* | cabeza 0.53 → 0.20; *caves* 0.27; word kept | now wrong |
| B29 *reflujo* | remove the Spanish label *reflujo* | protected → changed to *reflejo* (0.75) | now wrong: a correct word damaged |
| B10 *Hydroxizine* | remove the entity hydroxyzine | Hydroxyzine 1.00 → kept as an unknown name | now wrong: the typo stays |
| B06 *Celebex* | remove the celecoxib relation and add a false `fosphenytoin (Cerebyx) TREATS arthritis` | Celebrex 0.991 → 0.934; *Cerebyx* rises from 0.000 to 0.029 | still right, but the false fact pulls towards the wrong drug |
| B11 *Hydralazene* | add a false `hydroxyzine TREATS hypertension` | Hydralazine 1.00 → 1.00 | unchanged: spelling filter |

## 3.8 What the experiments say

**Do the relations improve accuracy?** Yes. On the same data, correction accuracy goes from 0.182 to 0.773 and detection F1 from 0.455 to 0.857. I checked all 13 errors that Strategy 2 fixes and Strategy 1 doesn't. In every one, the winning candidate is a graph entity with a relation path to another entity in the same sentence. Examples: `amoxicillin -TREATS-> bacterial_infection`, `wheezing -SYMPTOM_OF-> asthma`, `crohns -AFFECTS-> ileum` (the *ilium → ileum* mix-up), `lisinopril -TREATS-> hypertension`.

Two separate things are going on. The graph supplies candidates the dictionary doesn't have at all, and the relations choose between candidates that look alike. The B07 perturbation isolates the second effect: removing one TREATS edge drops *Celexa* from 0.97 to 0.63.

**Can the graph separate candidates that are lexically similar?** Yes, as long as the sentence mentions something the graph knows. For *Celebex*, the candidates *celebre* and *celebra* have lexical similarity 0.79, *celebrex* 0.88 and *cerebyx* 0.71. Only *celebrex* has a path to *arthritis*, and it ends at 0.991. Planting a false `Cerebyx TREATS arthritis` edge moves *Cerebyx* up from 0.000 to 0.029. That's the same mechanism working in the wrong direction. When no entity in the sentence is linked, every candidate gets rel = 0 and the ranking falls back to Strategy 1.

**Does it help keep valid Spanish and domain terms?** Yes. Named-entity preservation goes from 0.931 to 1.000, protected-term preservation from 0.934 to 0.984, and the false-correction rate from 0.016 to 0.004. Spanish labels protect *reflujo*, *acidez* and *dolor articular*. Aliases protect *HTN*, *AFib* and *Tylenol*. Taking the *reflujo* label out brings the false correction straight back.

**What happens when entities or relations are missing?** It depends on what is missing:

- **A relation.** The checker degrades gently. *Celexa* gets less confident but stays right, and *Celebrex* is still reached through a two-step path.
- **The entity or alias itself.** It fails outright, because nothing protects the word and nothing proposes the right form. *Acetaminophin* and *Hydroxizine* are kept, *cabesa* isn't fixed, and *Keytrudda* is never touched.
- **Unknown drugs spelled correctly** (*Jardiance*, *Ozempic*, *Dapagliflozin*, *rituximab*). These survive through the proper-noun and dictionary rules.
- **A lowercase medical word outside both graph and dictionary.** It can still be damaged (*glycemic → glycerin*).

**Can bad graph data cause bad corrections?** Yes. Removing the Spanish label *reflujo* makes the checker change a correct word to *reflejo* (0.75), and a false `Cerebyx TREATS arthritis` edge pulls *Celebex* towards the wrong drug.

The most worrying case came from an earlier version. With *hydroxyzine* removed from the graph, *Hydroxizine* became *Hydralazine* with a posterior of 1.00: a blood-pressure drug in place of an antihistamine. The sentence-start rule in Section 3.5 now keeps the typo instead. That is a safer failure, but the rule doesn't cover every case. A misspelled drug that sits close to another drug's label can still be pulled towards it.

Two things limited the damage in these tests:

- a graph candidate must be close in spelling, so *Lamisil* never became a candidate for *Lamictel*;
- redundant paths keep the right answer reachable when one edge disappears (*Celebrex* through *joint pain*).

But a high posterior says nothing about whether the fact behind it is true.

## 3.9 Hard cases and failures (Task B)

**B12, *a fracture of the **ileum** near the hip* (should be *ilium*).** The ranking mechanism loses.

- The sentence links to `pelvic_fracture` and `chest_xray`, and *ilium* gets the full graph bonus (`pelvic_fracture -AFFECTS-> ilium`).
- It still loses, 0.04 to 0.96, because three things work against it:
  - the general real-word edit cost (0.7 + 0.5, times β = 3);
  - the bonus for keeping the typed word;
  - the language model, which prefers the more common *ileum* by 4 nats.

Graph-derived look-alike pairs are treated like any edit-distance alternative instead of a trusted confusion set. That is a design choice, and it turned out wrong here.

**B15, *an enlarged **prostrate*** (should be *prostate*).** This is ranking plus entity recognition. *prostate* completes the graph label *enlarged prostate*, which is related to *urinary retention*, but it still scores 0.10 against 0.90. *prostrate* is an ordinary English word and not a graph entity, so mix-up check (d) never runs, and the general real-word path charges for the edit.

**B26, *Prescribed amoxicilina for **neumonia*** (expected *neumonía*).** This is contextual ambiguity combined with language identification. *pneumonia* and *neumonía* are labels of the same entity and get the same graph bonus. The English words around it and the English language model pick *pneumonia*. The graph knows the two forms mean the same thing, but not which language the writer wanted. You could fairly argue that *pneumonia* is an acceptable answer, which suggests scoring at the entity level as well as the string level.

**B33, *prescribed **Keytrudda*** (expected *Keytruda*).** The graph doesn't cover this drug. With no graph entry, it is a capitalised unknown word and is kept as a name.

**B31, *glycemic control* → *glycerin*.** A coverage gap again, for a different kind of word. *glycemic* is a normal medical adjective, not a named entity, and it is in neither the dictionary nor the graph. The Brown/Reuters model strongly prefers *glycerin*. A full medical vocabulary such as UMLS (Bodenreider, 2004) would cover it.

**B14, *one **does** of insulin* (should be *dose*).** Contextual ambiguity. *dose/does* is a confusion set, but the language model is nearly split (0.44 vs 0.55), and the graph has no concept of *dose*, so it can't tip the balance.

## 3.10 How the test sets were used

I want to be upfront about this, because it affects how much weight the Task B numbers can bear.

**Task A** parameters were tuned only on the development set. After an independent review of the code, I fixed a bug in the trigram model: history counts were taken after pruning, which made some probabilities far too high. I then re-ran the tuning, again on the development set only. I had seen test results before that fix, but nothing in the fix or the re-tuning used them.

**Task B is less clean.** Three general rules in Strategy 2 were added after I looked at Strategy 2 failures on the test set:

1. hyphenated words such as *x-ray* count as words and can be linked;
2. accent-insensitive linking no longer protects an unaccented misspelling such as *hipertension*;
3. a capitalised unknown word close to a graph label is checked rather than kept as a name (*Celexia*).

None of these rules mentions a specific sentence, and κ and ν were tuned on the development set afterwards. The graph's contents were never changed after evaluation. Still, these rules were prompted by test sentences, so the Strategy 2 test numbers are probably somewhat optimistic. Section 3.11 reports a second test set that had no part in those changes.

## 3.11 A second test set, and a correction to the entity metric

**The metric.** An interim version of this evaluation reported named-entity preservation of 0.833 for Strategy 1 and 0.667 for Strategy 2, which looked as if the graph was damaging entities. It wasn't. The entity labels included misspelled mentions such as *pnuemonia* and *Celebex*, so each correct fix counted as a lost entity. Of the 16 changes counted against Strategy 2, 15 were correct fixes. The other was *neumonia → pneumonia* (B26), a wrong fix to a word that was already misspelled. Preservation now covers correctly written entities only, and misspelled ones are scored as entity correction.

**A real weakness.** With the metric fixed, one true violation was left on the development set: *Eliquis → Liquid*. That led to the sentence-start rule in Section 3.5. It removed the only false correction on the development set and changed no output on either test set. The rule is not complete: a drug name within one edit of an ordinary word (*Lyrica*, *lyrics*) is still at risk at the start of a sentence if the graph doesn't list it.

**The second test set.** `data/independent_task_b.json` has 25 new sentences with 12 errors. It was not used for tuning or for choosing any rule.

| System | Correction acc. | FCR | NE preservation | Protected terms | Detection P / R / F1 | Sentence acc. |
|---|---|---|---|---|---|---|
| Task A checker, unchanged | 0.417 (5/12) | 0.082 | 1.000 (15/15) | 0.793 (23/29) | 0.184 / 0.583 / 0.280 | 0.520 |
| Strategy 1 | 0.500 (6/12) | 0.005 | 1.000 (15/15) | 1.000 (29/29) | 0.350 / 0.583 / 0.438 | 0.760 |
| Strategy 2 | 0.500 (6/12) | 0.005 | 1.000 (15/15) | 1.000 (29/29) | 0.438 / 0.583 / 0.500 | 0.760 |

Strategy 2 corrects no more errors than Strategy 1 here. Its only gain is fewer false alarms (9 instead of 13).

The main reason is coverage. The expected word is in the graph for only 3 of the 12 errors (*ilium*, *diabetes*, *infección*), against 19 of 22 in the first set. Strategy 1 already fixes two of those three, and the third, *ileum → ilium*, is the known failure B12. Words such as *levothyroxine*, *lumbar* and *mucous* are in neither strategy's reach.

So the two sets answer different questions. The first shows what the graph does when it covers the text. The second shows that it adds almost nothing when it doesn't. With 12 errors, one sentence moves correction accuracy by 8 points, so small differences mean little.

To reproduce it, run `python evaluate_task_b.py --dataset independent_task_b.json --tag task_b_independent` from `evaluation/`.

# 4. Proposed architecture

![Proposed architecture](figures/architecture.png)

The diagram generalises what I built. The stages are:

1. pre-processing and language identification;
2. entity recognition and linking against the graph;
3. protection rules;
4. detection of non-word, real-word and entity mix-up errors;
5. candidate generation from the dictionary, phonetic codes and graph labels;
6. one log-linear ranking over lexical, context and graph scores;
7. a confidence-based decision;
8. a feedback loop. User decisions feed the personal dictionary, suggest new graph aliases and, over time, re-tune the weights.

The assignment's questions, answered against the experiments:

**Linking misspelled words to graph entities.** Exact, accent-insensitive matching handles well-formed mentions. Misspelled ones need fuzzy matching: weighted edit distance plus Metaphone over every label in every language, as in mechanism (b). My prototype scans all labels. A real system would index them, either with a SymSpell-style deletion index or character n-grams. A dense multilingual linker (Botha et al., 2020) would help with badly mangled mentions. Capitalised unknown words near a graph label have to be checked, not protected. Before I added that rule, *Celexia* slipped through as a "name".

**Telling apart entities with similar names.** Prefer the candidate that fits with the other entities in the sentence (path-based relatedness), which is a local version of Babelfy's coherence idea (Moro et al., 2014). Entity types should constrain it too: the word after *prescribed* should be a drug. B06 and B07 show coherence picking *Celebrex* and *Celexa* from their look-alikes. A production system should also keep curated look-alike lists built from the graph and treat them like confusion sets. B12 shows what goes wrong when they are treated as ordinary edit-distance alternatives.

**Cross-language correction.** All labels hang off one language-independent entity. A misspelling in either language therefore reaches the same entity, and the same relations score it (*cabesa* → *dolor de cabeza* → `headache`). The candidate's language should agree with the token's detected language. When the graph says two forms are equivalent (B26), the choice should go back to the user.

**Combining the graph with lexical and context scores.** A log-linear model with weights learned on held-out data, as implemented here. Each term is visible in the UI, and if the graph has nothing to say, the term is simply zero. The context term could be swapped for a multilingual masked LM, for example XLM-R pseudo-log-likelihood. Graph relatedness could be backed up by graph-embedding similarity (TransE; Bordes et al., 2013) for entities without a short path between them.

**Words not in the graph.** Fall back to Strategy 1, keep capitalised unknown words as names, and never push a graph candidate that isn't close in spelling. The UI should say when an entity is unknown and offer to add it.

**Wrong, incomplete or outdated graph data.** The perturbation results make the case for four safeguards:

- record where each fact came from and when, and draw facts from maintained sources (UMLS/RxNorm, Wikidata) on a schedule;
- don't let the graph term overrule the language model by more than a set margin;
- treat several independent paths as more trustworthy than one;
- log every time a user rejects a graph-driven correction, and send repeated rejections to whoever maintains the graph.

In an earlier version, one missing entity was enough to produce *Hydroxizine → Hydralazine* at full confidence (Section 3.8).

**Avoiding unnecessary corrections.** Protect linked mentions in every language, keep domain and user dictionaries, use bilingual dictionaries with per-token language detection, and penalise switching language. Protected-term preservation went from 0.820 (Task A as-is) to 0.934 (Strategy 1) to 0.984 (Strategy 2), and Strategy 2 left all 29 correctly written entities alone.

**When to keep the word or ask.**

- Keep the original when the top posterior is below τ, or when nothing passes the spelling filter.
- Always ask when a correction would change one entity into a different one (a drug, a dose, a body part). In clinical text that should never happen silently.
- Ask when the top two candidates are the same entity in different languages (B26).
- Ask when the graph is the only evidence and the language model disagrees.

**New languages and domains.** A new language needs three things:

- labels for the existing entities, which can mostly be pulled from Wikidata or UMLS;
- a dictionary and frequency list (wordfreq covers about 40 languages);
- a small language model.

The relations don't change, because they are language-independent. A new domain needs its own graph with the same structure (entities, labels, aliases, typed relations) and a small labelled development set to re-tune κ and ν.

# 5. Comparing ways to add structured knowledge

| Approach | How knowledge is used | Accuracy | Multilingual | Data needed | Compute | Explainable? |
|---|---|---|---|---|---|---|
| dictionary with entity aliases | graph labels added to the word list | fixes unknown entities, keeps aliases; can't choose between look-alikes | yes, if labels exist | labels only | very low | yes |
| entity linking + relation-based ranking (built here) | link the context, score candidates by graph paths | resolves look-alikes when the sentence mentions a related entity (0.182 → 0.773) | relations shared across languages | labels and relations; falls back to the dictionary row when relations are missing | low (two-step search) | yes, the path is shown |
| graph-wide semantic coherence (Babelfy) | most coherent reading over a large semantic network | better on long texts with many entities | very good (BabelNet) | a large network | medium | partly |
| graph embeddings (TransE etc.) | vector similarity between candidate and context entities | handles entities with no short path; smoother scores | vectors are language-independent | training on a large graph; new entities start cold | medium (offline training) | hardly |
| language model + graph (ERNIE, K-BERT) | entity vectors or triples injected into a transformer | highest with rich context; can learn when to trust the graph | needs multilingual pre-training | lots of data and a GPU | high | hardly, and prone to "knowledge noise" |

What I built is the second row, which in practice also includes the first. I chose it for three reasons:

- It fits what I had: no GPU and an 85-entity graph.
- Every correction can be traced to a specific path in the graph, which matters a lot for clinical use.
- It changed decisions in the experiments, as Section 3.8 shows.

It can also be upgraded later with embeddings or a stronger language model without changing how the rest of the system works. ERNIE (Zhang et al., 2019) and K-BERT (Liu et al., 2020) represent the last row.

# 6. Literature

I read four papers closely. Each entry below covers the five points the assignment asks for: problem, method, role of structured knowledge, evaluation and limitations, and relevance to my checker.

### [L1] Fivez, Šuster and Daelemans (2017). *Unsupervised context-sensitive spelling correction of clinical free-text with word and character n-gram embeddings.* BioNLP 2017.

- **Problem:** misspellings in clinical notes (MIMIC-III), where general checkers stumble over medical vocabulary.
- **Method:** candidates are lexicon words within Damerau-Levenshtein distance 2, plus Double Metaphone matches within distance 1, the same idea as my edit-distance and Metaphone candidates. They are ranked by a weighted cosine similarity between each candidate's fastText vector (word and character n-grams, trained on 425M words of MIMIC-III) and the vectors of a 9-word context window. Out-of-vocabulary candidates get a tuned penalty.
- **Structured knowledge:** only as a word list. The reference lexicon includes the UMLS SPECIALIST lexicon, but no relations between concepts are used. The contextual knowledge comes from the embeddings.
- **Evaluation and limitations:** parameters were tuned on synthetic misspellings, and the test set is real misspellings manually annotated in MIMIC-III notes, scored by accuracy. The method beats HunSpell and Lai et al.'s (2015) noisy-channel tool, and it beats their own re-implementation of that noisy-channel model trained on the same data. The authors say there is still room for improvement, especially for out-of-vocabulary corrections.
- **Relevance:** this is the closest paper to my ranking. It supports using context in clinical text, and its noisy-channel baseline is the same family as my Task A model. My results also show what embeddings can't give you. *Celebrex* and *Celexa* appear in near-identical "prescribed X for Y" contexts, so only a typed relation to *arthritis* or *depression* tells them apart.

### [L2] Botha, Shan and Gillick (2020). *Entity Linking in 100 Languages.* EMNLP 2020.

- **Problem:** linking mentions in many languages to one shared knowledge base (Wikidata).
- **Method:** a dual encoder puts mentions-in-context and entity descriptions into the same vector space. It is trained on Wikipedia hyperlinks in 104 languages against about 20 million Wikidata entities, with hard-negative mining and an auxiliary entity-pairing task, and retrieves entities by nearest-neighbour search.
- **Structured knowledge:** Wikidata supplies one language-independent entity per concept. Each entity is represented by its description text, which can come from any language's Wikipedia.
- **Evaluation and limitations:** evaluated on Mewsli-9, a new dataset of WikiNews articles in nine languages linked to Wikidata, and on TR2016-hard. The authors break results down by entity frequency. They say rare entities and low-resource languages remain hard, and they call for more zero- and few-shot evaluation.
- **Relevance:** this addresses the assignment question about linking misspelled words to entities across languages. My label-based fuzzy matcher is a lightweight stand-in. A dense linker would catch more mangled mentions, and entities whose surface forms I never listed (B19 once its alias is removed).

### [L3] Moro, Raganato and Navigli (2014). *Entity Linking meets Word Sense Disambiguation: a Unified Approach* (Babelfy). TACL 2.

- **Problem:** working out word senses and named entities together, in any language.
- **Method:** random walks over BabelNet give each concept a semantic signature. The candidate meanings of every fragment of the text form a graph, and its densest subgraph is taken as the most coherent reading.
- **Structured knowledge:** it is everything here. The decision comes entirely from graph coherence.
- **Evaluation and limitations:** six datasets: four for sense disambiguation (multilingual SemEval-2013 task 12, SemEval-2007 tasks 7 and 17, Senseval-3) and two for entity linking (KORE50, short and highly ambiguous sentences; AIDA-CoNLL). The authors report state-of-the-art results on both tasks. They don't list limitations as such. The obvious one, my inference rather than their claim, is that everything depends on what BabelNet covers.
- **Relevance:** my relatedness score is a small, local version of the same idea: pick the candidate that fits the other entities. My results show where it works (the look-alike drugs) and where a local, two-step version struggles. With one context entity or none, my score says little, and in B12 it is drowned out by the other terms.

### [L4] Liu, Zhou, Zhao, Wang, Ju, Deng and Wang (2020). *K-BERT: Enabling Language Representation with Knowledge Graph.* AAAI 2020.

- **Problem:** pre-trained language models lack domain knowledge, and simply pasting triples into the input adds "knowledge noise" that changes the sentence's meaning.
- **Method:** triples matching entities in the sentence are attached as branches of a sentence tree. Soft position embeddings and a visibility matrix control which tokens can see the added knowledge.
- **Structured knowledge:** three Chinese graphs supply triples: CN-DBpedia (encyclopedic), HowNet (lexical) and MedicalKG, the authors' own medical graph of symptoms, diseases, body parts and treatments. The graphs are used only during fine-tuning and inference, so no new pre-training is needed.
- **Evaluation and limitations:** twelve Chinese tasks, eight open-domain and four domain-specific (finance QA, law QA, finance NER, medicine NER). The authors stress the domain gains, where K-BERT clearly beats BERT. On open-domain tasks the picture is mixed: sentiment tasks barely change, while open-domain NER improves. There is no limitations section. Their ablation shows that without the visible matrix, the injected knowledge makes some results worse than plain BERT, and they list filtering unimportant triples by context as future work.
- **Relevance:** this is the heavyweight end of Section 5. Its "knowledge noise" finding is what my perturbation experiment measured on a small scale: one false triple pulled the ranking towards the wrong drug. That is a good argument for keeping the graph's contribution additive, gated by spelling similarity and visible to the user.

### How they compare

All four papers agree that spelling and frequency aren't enough and that context has to come in somewhere. Where they disagree is where the knowledge should live.

| Paper | Where knowledge lives | What it needs | Explainable? | Fit for spell checking |
|---|---|---|---|---|
| L1 | word embeddings | only unlabelled domain text | no | no notion of which entity is which, so look-alikes stay close |
| L2 | a dense multilingual linker | lots of training data | no | finds the entity, but doesn't say which of two similar ones fits |
| L3 | explicit graph coherence | a large network | yes | coherence is what separates look-alikes, when the text mentions related concepts |
| L4 | knowledge fused into the language model | GPU training | no | highest ceiling, real noise risk |

For a small, safety-sensitive, bilingual checker, I think the evidence points to an explicit graph-coherence signal (L3) on top of a lexical and context ranker (L1). Dense linking (L2) is the way to scale up coverage, and fusing knowledge into the LM (L4) is a later step. That is roughly the system I built. Its failures line up with what these papers report or imply. Out-of-vocabulary and rare items are the hard part in L1 and L2, and wrong or irrelevant knowledge does damage in L4.

# 7. Why this enhancement

**Accuracy.** Correction accuracy rose from 0.182 to 0.773 on identical data. The gains are concentrated where the graph adds information: drug names, aliases and Spanish labels.

**Meaning.** Typed relations (TREATS, AFFECTS, PART_OF) pick between look-alike drugs and anatomy terms by what they mean rather than how they are spelled.

**Multilingual support.** Labels in both languages share one entity and one set of relations. Spanish and mixed text work without any Spanish-specific rules (protected-term preservation 0.984).

**Coverage.** This is the weak spot. A missing relation does little harm; a missing entity can do a lot. That is why the architecture adds provenance, an "ask before changing an entity" rule and a feedback loop.

**Compute.** Each candidate needs a dictionary lookup, a bounded edit-distance search and at most a two-step graph search. Everything runs on a CPU in milliseconds for English and about a second per text in the bilingual KG mode. Most of that second goes on generating two-edit candidates in two languages, which an index would remove.

**Scale.** The label index and short path searches work on much larger graphs if they are stored in something like Neo4j with precomputed neighbourhoods, and a new language only needs new labels.

**Explainability.** Every correction comes with its score breakdown and the graph path behind it. Clinicians need that before they will trust the tool, and it also makes graph errors visible to whoever maintains the graph.

# 8. Where this would help in practice

**Clinical notes and e-prescribing.** Clinicians type drug names in a hurry. A normal checker either leaves *Celebex* and *Hydroxizine* alone or turns them into dictionary words (*Celebre*, *warfare*). The graph-assisted checker proposes *Celebrex* because the note mentions arthritis. It also leaves *HTN*, *AFib*, brand/generic pairs and Spanish patient instructions (*dolor de cabeza*) untouched. Given the *Hydroxizine → Hydralazine* result, any suggestion that swaps one drug for another should need a click to confirm, never happen automatically.

**E-commerce search.** Shoppers type *samsng galxy bud* or mix languages (*zapatillas nike air max*). A product graph of brands, product lines, categories and names in several languages ("AirPods" = "auriculares Apple") lets the checker correct towards products that exist and fit with the rest of the query. It also stops it "fixing" brand names like *Xiaomi* or model codes, and lets it leave a new product name alone instead of rewriting it.

**Banking and financial messages.** Payment references and compliance reports are full of bank names, tickers and abbreviations (IBAN, SWIFT, KYC) that a general dictionary flags as errors. A finance graph of issuers, instruments and markets would protect those, pick between similar names by context (*Barclays* vs *Barclay*), and handle the mix of languages common in international operations.

# 9. Conclusion

For Task A, a carefully built noisy-channel ranker beats the dictionary + edit-distance baseline on every detection metric. It combines a weighted error model, phonetic candidates, a Kneser-Ney context model, protection rules and the option to keep a word when unsure. Correction accuracy rises by 17 points and false corrections drop by about two thirds.

Task B shows what lexical and context models are missing for domain text: knowledge of the entities themselves. A small bilingual healthcare graph lifts correction accuracy from 0.18 to 0.77, and every decision can be traced to a relation. The perturbation experiment is the caveat I'd stress. When the graph is missing an entity or contains a wrong fact, the checker can be confidently wrong. The architecture I propose answers that with agreement between signals, provenance for every fact, and a rule that entity-changing corrections always go to the user. The Task B numbers should also be read with Section 3.10 in mind.

# Use of AI tools

AI assistants were used to help write and debug code, run and check experiments, and draft and edit parts of this report. The group reviewed and tested all submitted work and is responsible for it. Every reported number comes from the scripts in the repository.

# References

* Bird, S., Klein, E., and Loper, E. (2009). *Natural Language Processing with Python*. O'Reilly. (NLTK and the Brown, Reuters-21578, Words, Names and CESS-ESP corpora.)
* Bodenreider, O. (2004). The Unified Medical Language System (UMLS): integrating biomedical terminology. *Nucleic Acids Research*, 32(Database issue), D267–D270.
* Bordes, A., Usunier, N., Garcia-Durán, A., Weston, J., and Yakhnenko, O. (2013). Translating embeddings for modeling multi-relational data. *Advances in Neural Information Processing Systems 26*.
* Botha, J. A., Shan, Z., and Gillick, D. (2020). Entity linking in 100 languages. *Proceedings of EMNLP 2020*, 7833–7845.
* Brill, E., and Moore, R. C. (2000). An improved error model for noisy channel spelling correction. *Proceedings of ACL 2000*, 286–293.
* Chen, S. F., and Goodman, J. (1999). An empirical study of smoothing techniques for language modeling. *Computer Speech & Language*, 13(4), 359–394.
* Fivez, P., Šuster, S., and Daelemans, W. (2017). Unsupervised context-sensitive spelling correction of clinical free-text with word and character n-gram embeddings. *Proceedings of BioNLP 2017*, 143–148.
* Golding, A. R., and Roth, D. (1999). A Winnow-based approach to context-sensitive spelling correction. *Machine Learning*, 34, 107–130.
* Hagberg, A., Schult, D., and Swart, P. (2008). Exploring network structure, dynamics, and function using NetworkX. *Proceedings of SciPy 2008*.
* Institute for Safe Medication Practices (ISMP). *List of Confused Drug Names*.
* Kernighan, M. D., Church, K. W., and Gale, W. A. (1990). A spelling correction program based on a noisy channel model. *Proceedings of COLING 1990*.
* Kneser, R., and Ney, H. (1995). Improved backing-off for m-gram language modeling. *Proceedings of ICASSP 1995*, 181–184.
* Lai, K. H., Topaz, M., Goss, F. R., and Zhou, L. (2015). Automated misspelling detection and correction in clinical free-text records. *Journal of Biomedical Informatics*, 55, 188–195.
* Liu, W., Zhou, P., Zhao, Z., Wang, Z., Ju, Q., Deng, H., and Wang, P. (2020). K-BERT: Enabling language representation with knowledge graph. *Proceedings of AAAI 2020*, 34(03), 2901–2908.
* Mays, E., Damerau, F. J., and Mercer, R. L. (1991). Context based spelling correction. *Information Processing & Management*, 27(5), 517–522.
* Moro, A., Raganato, A., and Navigli, R. (2014). Entity linking meets word sense disambiguation: a unified approach. *Transactions of the ACL*, 2, 231–244.
* Philips, L. (1990). Hanging on the Metaphone. *Computer Language*, 7(12), 39–43.
* Speer, R. (2022). *wordfreq* (v3). Zenodo. https://github.com/rspeer/wordfreq
* Zhang, Z., Han, X., Liu, Z., Jiang, X., Sun, M., and Liu, Q. (2019). ERNIE: Enhanced language representation with informative entities. *Proceedings of ACL 2019*, 1441–1451.

# Appendix: where each deliverable is

| Deliverable | Location |
|---|---|
| source code and frontend | `app.py`, `speller/`, `kg/`, `templates/`, `static/` |
| dependencies and lab instructions | `requirements.txt`, `setup_resources.py`, `README.md`, `run_all.sh` |
| labelled datasets | `data/eval_task_a.{json,csv}`, `data/dev_task_a.*`, `data/eval_task_b.{json,csv}`, `data/dev_task_b.json`, `data/independent_task_b.{json,csv}` |
| baseline vs intelligent checker | `results/task_a_summary.json`, `task_a_per_sentence.csv`, `task_a_details.json`, `task_a_metrics.png` |
| knowledge graph | `data/kg/healthcare_kg.{json,graphml,png}`, `kg/build_kg.py`, `report/figures/kg_*.png` |
| graph-assisted correction code | `kg/kg_checker.py`, `kg/knowledge_graph.py` |
| Strategy 1 vs Strategy 2 | `results/task_b_summary.json`, `task_b_details.json`, `task_b_per_sentence.csv`, `task_b_metrics.png`; holdout: `results/task_b_independent_*` |
| perturbation results | `results/task_b_perturbation.{json,md}` |
| tuning logs | `results/tuning_task_a.json`, `results/tuning_task_b.json` |
| screenshots | `screenshots/01–08_*.png`; virtual lab: `screenshots/virtual_lab/` |
| code and output (PDF/HTML) | `report/Code_and_Output.{pdf,html}` (`python report/make_code_listing.py`) |
