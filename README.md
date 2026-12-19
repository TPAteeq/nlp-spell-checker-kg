# Intelligent Spell Checker with Knowledge-Graph-Assisted Multilingual Correction

NLP Applications, Assignment 1, Problem Statement 5.

**Task A** is a web spell checker (Flask backend, HTML/JS frontend). It catches non-word and real-word errors. Candidates come from weighted edit distance, Metaphone codes and confusion sets, and are ranked with a noisy-channel model that uses a Kneser-Ney language model. It leaves names, abbreviations and technical terms alone, and keeps a word when no candidate is convincing. It is compared against a plain dictionary + edit-distance checker.

**Task B** adds a small healthcare knowledge graph with English and Spanish labels (NetworkX). The graph protects entity names, proposes them as candidates, favours candidates related to the rest of the sentence, and spots mix-ups between look-alike entities. It also includes a perturbation experiment that removes or corrupts parts of the graph.

The full write-up is `report/Technical_Report.docx` (source: `report/Technical_Report.md`).

## 1. Setup (Linux or macOS, Python 3.9–3.12)

```bash
cd <project folder>
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python setup_resources.py          # downloads the NLTK corpora into ./nltk_data
```

The first time the checker runs, it builds its dictionaries, phonetic index and language models, then caches them in `./cache`. That takes about a minute for English and 20 seconds for Spanish. After that, start-up takes a second or two.

If the lab has no internet, run `setup_resources.py` once on a connected machine and copy the `nltk_data/` folder across. `wordfreq` ships its data inside the pip package, so it needs nothing extra.

I tested these exact steps in an empty folder with a fresh virtual environment, followed by `run_all.sh`.

## 2. Running the web app

```bash
python app.py                      # http://127.0.0.1:5050
PORT=8000 HOST=0.0.0.0 python app.py   # other port / host
```

The default port is 5050, not Flask's usual 5000, because macOS uses 5000 for AirPlay.

In the browser:

1. **Pick a mode.** The options are:
   - *Intelligent* (Task A)
   - *Baseline* (dictionary + edit distance)
   - *Strategy 1* (lexical + context, English and Spanish)
   - *Strategy 2* (Strategy 1 + the healthcare graph)
2. **Check the text.** Type or paste a few sentences, or pick an example, and click **Check spelling**.
3. **Read the highlighting:**
   - red: non-words
   - orange: real-word errors
   - purple: misspelled proper nouns
   - dashed underline: the checker wasn't sure and kept the original
   - dotted green: protected terms (hover for the reason)
4. **Inspect a word.** Click a highlighted word to see its ranked candidates. Each row shows:
   - lexical similarity
   - phonetic match
   - context relevance
   - frequency
   - KG score
   - final score
   - the edits behind it

   In Strategy 2 you also see the graph path that supported a candidate.
5. **Decide.** **Accept** the suggestion, **Reject** it, click another candidate to use it instead, or **Add to dictionary**.
6. **Compare and send.** The original and corrected text are shown side by side. **Send final text to server** prints your approved version in the terminal.

The terminal also shows the original text, the corrected text and the top candidates for every check.

You can call the API directly:

```bash
curl -s -X POST http://127.0.0.1:5050/api/check -H 'Content-Type: application/json' \
     -d '{"text":"Teh studnets were exited. I want a peace of cake.","mode":"intelligent"}'
```

## 3. Reproducing the results

```bash
bash run_all.sh     # datasets, graph, tuning, evaluations, perturbation, figures (about 10 minutes)
# If you use a virtual environment that isn't activated:  PYTHON=/path/to/.venv/bin/python bash run_all.sh
```

To run the steps one at a time:

| Step | Command | Output |
|---|---|---|
| Task A datasets (test + dev) | `python data/build_task_a_datasets.py` | `data/eval_task_a.*`, `data/dev_task_a.*` |
| Task B datasets (test + dev) | `python data/build_task_b_dataset.py` | `data/eval_task_b.*`, `data/dev_task_b.json` |
| Knowledge graph | `python kg/build_kg.py` | `data/kg/healthcare_kg.{json,graphml,png}` |
| Tune Task A weights (dev set only) | `cd evaluation && python tune_weights.py` | `results/tuning_task_a.json` |
| Task A evaluation | `python evaluate_task_a.py` | `results/task_a_*` |
| Tune graph weights (dev set only) | `python evaluate_task_b.py --tune` | `results/tuning_task_b.json` |
| Task B evaluation | `python evaluate_task_b.py` | `results/task_b_*` |
| Task B second test set | `python evaluate_task_b.py --dataset independent_task_b.json --tag task_b_independent` | `results/task_b_independent_*` |
| Perturbation experiment | `python perturbation.py` | `results/task_b_perturbation.{json,md}` |
| Figures | `python make_figures.py` | `report/figures/*.png` |
| Screenshots (app must be running) | `python screenshots/take_screenshots.py` | `screenshots/*.png` |

The tuning scripts report the best parameters but don't edit the code. The defaults live in `speller/checker.py` (`DEFAULTS`) and `kg/kg_checker.py` (`KG_PARAMS`). The evaluation scripts print a warning if those defaults differ from the tuned values.

## 4. Results

**Task A** (48 held-out sentences, 46 errors):

| System | Precision | Recall | F1 | Correction acc. | False-correction rate |
|---|---|---|---|---|---|
| Baseline | 0.653 | 0.696 | 0.674 | 0.587 | 0.026 |
| Intelligent checker | 0.913 | 0.913 | 0.913 | 0.761 | 0.009 |

**Task B** (healthcare, English + Spanish, 35 sentences, 22 errors; 29 correctly written entities):

| System | Correction acc. | False-correction rate | Named-entity preservation | Detection F1 |
|---|---|---|---|---|
| Task A checker, unchanged | 0.136 | 0.060 | 0.931 | 0.316 |
| Strategy 1 (lexical + context) | 0.182 | 0.016 | 0.931 | 0.455 |
| Strategy 2 (+ knowledge graph) | 0.773 | 0.004 | 1.000 | 0.857 |

Read the Task B numbers with Section 3.10 of the report in mind. Three rules in Strategy 2 were added after I looked at failures on the test sentences, so those figures are probably a bit optimistic. On a second set of 25 sentences (`data/independent_task_b.json`, report Section 3.11) both strategies correct 6 of 12 errors, because the graph covers only 3 of them.

## 5. Project layout

```
app.py                      Flask backend; prints original/corrected text to the terminal
templates/index.html        web page
static/app.js, style.css    highlighting, accept/reject/choose, score tables
speller/
  tokenizer.py              tokenizer that keeps character offsets; sentence splitting
  edit_distance.py          weighted Damerau-Levenshtein distance with the list of edits
  resources.py              dictionaries, frequencies, Metaphone index, Kneser-Ney model (cached)
  checker.py                IntelligentSpellChecker (Task A)
  baseline.py               BaselineSpellChecker (dictionary + edit distance)
kg/
  build_kg.py               the healthcare graph: 85 entities, 6 relation types, EN/ES labels
  knowledge_graph.py        NetworkX graph, label index, linking, relatedness, perturbation helpers
  kg_checker.py             MultilingualSpellChecker (Strategy 1), KGSpellChecker (Strategy 2)
data/                       word lists, confusion sets, labelled datasets, graph files
evaluation/                 metrics, tuning, evaluation, perturbation, figure scripts
results/                    experiment outputs (JSON, CSV, Markdown, PNG)
report/                     report and figures
screenshots/                screenshots and the script that takes them
screenshots/virtual_lab/    screenshots of the run on BITS Prayogshala
```

When you submit, you can leave out `.venv/`, `cache/` and `nltk_data/`. They are large and the setup steps recreate them.

## 6. Resources used

- NLTK, with the Brown, Reuters, Words, Names and CESS-ESP corpora
- wordfreq
- jellyfish (Metaphone)
- NetworkX
- Flask
- Matplotlib

No pretrained neural models are used. Full references are in the report.
