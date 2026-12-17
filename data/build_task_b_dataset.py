"""Builds the labelled Task B dataset (healthcare, English + Spanish).

Each entry: (category, language, original, expected, preserve, kg_coverage)
* preserve     : protected domain / multilingual terms that should remain unchanged
* named_entities: manually reviewed clinical entity mentions used only for NE preservation
* kg_coverage  : "in_kg" if the entities involved are in the knowledge graph,
                 "not_in_kg" otherwise

    python data/build_task_b_dataset.py
"""
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from speller.tokenizer import tokenize  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

# Manually reviewed clinical named-entity mentions for the 35 evaluation records.
# This is intentionally narrower than `preserve`, which also includes ordinary
# domain vocabulary and foreign-language words. Matching is case-insensitive.
NAMED_ENTITIES = {
    "B01": ["pnuemonia", "x-ray"], "B02": ["hypertenshun"],
    "B03": ["amoxicilin"], "B04": ["Asthma"], "B05": ["diabetis", "HbA1c"],
    "B06": ["Celebex", "arthritis"], "B07": ["Celexia"], "B08": ["Lamictel"],
    "B09": ["Lamisill"], "B10": ["Hydroxizine"], "B11": ["Hydralazene"],
    "B12": ["x-ray", "ileum"], "B13": ["Crohn's", "ilium"],
    "B14": ["insulin"], "B15": ["prostrate"], "B16": ["HTN", "lisinopril"],
    "B17": ["Tylenol", "acetaminophen", "paracetamol"],
    "B18": ["MI", "AFib", "warfarin"], "B19": ["Acetaminophin"],
    "B20": ["Ventolinn", "asthma"], "B21": [], "B22": [],
    "B23": ["hipertension", "lisinoprel"], "B24": ["diabetes", "metformina"],
    "B25": ["ibuprofeno"], "B26": ["amoxicilina", "neumonia"],
    "B27": ["Metformin", "diabetes"], "B28": ["Atorvastatin"],
    "B29": ["omeprazol"], "B30": ["Cetirizine"], "B31": ["Jardiance"],
    "B32": ["Ozempic"], "B33": ["Keytrudda"], "B34": ["Dapagliflozin"],
    "B35": ["rituximab"],
    "BD01": ["metfromin"], "BD02": ["Zyrtek"], "BD03": ["Xanex"],
    "BD04": ["Lipitorr"], "BD05": ["Ibuprofin"], "BD06": ["ilium", "Crohn's"],
    "BD07": ["pian"], "BD08": ["Warfarin"], "BD09": ["ibuprofeno"],
    "BD10": [], "BD11": [], "BD12": ["Sumatriptan"], "BD13": ["Eliquis"]
}

DATA = [
    # --- misspelled domain-specific terminology
    ("domain_term", "en", "The patient was diagnosed with pnuemonia after a chest x-ray.",
     "The patient was diagnosed with pneumonia after a chest x-ray.", ["x-ray"], "in_kg"),
    ("domain_term", "en", "She has a long history of hypertenshun and high cholesterol.",
     "She has a long history of hypertension and high cholesterol.", ["cholesterol"], "in_kg"),
    ("domain_term", "en", "The doctor prescribed amoxicilin for the bacterial infection.",
     "The doctor prescribed amoxicillin for the bacterial infection.", ["infection"], "in_kg"),
    ("domain_term", "en", "Asthma patients may present with wheezng at night.",
     "Asthma patients may present with wheezing at night.", ["Asthma"], "in_kg"),
    ("domain_term", "en", "His diabetis is monitored with regular HbA1c tests.",
     "His diabetes is monitored with regular HbA1c tests.", ["HbA1c"], "in_kg"),
    # --- misspelled named entities with several plausible candidates
    ("ne_ambiguous", "en", "Celebex was prescribed for her knee arthritis.",
     "Celebrex was prescribed for her knee arthritis.", ["knee", "arthritis"], "in_kg"),
    ("ne_ambiguous", "en", "He started Celexia for depression last month.",
     "He started Celexa for depression last month.", ["depression"], "in_kg"),
    ("ne_ambiguous", "en", "Lamictel was added to control his seizures.",
     "Lamictal was added to control his seizures.", ["seizures"], "in_kg"),
    ("ne_ambiguous", "en", "Lamisill cream was applied to the fungal infection.",
     "Lamisil cream was applied to the fungal infection.", ["fungal", "infection"], "in_kg"),
    ("ne_ambiguous", "en", "Hydroxizine helped relieve the itching overnight.",
     "Hydroxyzine helped relieve the itching overnight.", ["itching"], "in_kg"),
    ("ne_ambiguous", "en", "Hydralazene was given to lower her blood pressure.",
     "Hydralazine was given to lower her blood pressure.", ["blood", "pressure"], "in_kg"),
    # --- words whose correct form depends on the context
    ("context_meaning", "en", "The x-ray showed a fracture of the ileum near the hip.",
     "The x-ray showed a fracture of the ilium near the hip.", ["x-ray", "fracture"], "in_kg"),
    ("context_meaning", "en", "Crohn's disease often causes inflammation of the ilium and small intestine.",
     "Crohn's disease often causes inflammation of the ileum and small intestine.",
     ["Crohn's", "intestine"], "in_kg"),
    ("context_meaning", "en", "Take one does of insulin before each meal.",
     "Take one dose of insulin before each meal.", ["insulin"], "in_kg"),
    ("context_meaning", "en", "An enlarged prostrate can cause urinary retention.",
     "An enlarged prostate can cause urinary retention.", ["urinary", "retention"], "in_kg"),
    # --- different names, abbreviations, aliases
    ("alias", "en", "Patient with HTN was started on lisinopril.",
     "Patient with HTN was started on lisinopril.", ["HTN", "lisinopril"], "in_kg"),
    ("alias", "en", "Tylenol contains acetaminophen, also called paracetamol.",
     "Tylenol contains acetaminophen, also called paracetamol.",
     ["Tylenol", "acetaminophen", "paracetamol"], "in_kg"),
    ("alias", "en", "History of MI and AFib, currently on warfarin.",
     "History of MI and AFib, currently on warfarin.", ["MI", "AFib", "warfarin"], "in_kg"),
    ("alias", "en", "Acetaminophin was given for the fever.",
     "Acetaminophen was given for the fever.", ["fever"], "in_kg"),
    ("alias", "en", "Ventolinn inhaler was used for the asthma attack.",
     "Ventolin inhaler was used for the asthma attack.", ["asthma"], "in_kg"),
    # --- English + Spanish (code-mixed or Spanish)
    ("code_mixed", "en-es", "The paciente has fiebre and dolor de cabeza.",
     "The paciente has fiebre and dolor de cabeza.", ["paciente", "fiebre", "dolor", "cabeza"], "in_kg"),
    ("code_mixed", "en-es", "Patient reports dolor de cabesa since Monday.",
     "Patient reports dolor de cabeza since Monday.", ["dolor", "Monday"], "in_kg"),
    ("code_mixed", "es", "El paciente tiene hipertension y toma lisinoprel.",
     "El paciente tiene hipertensión y toma lisinopril.", ["paciente"], "in_kg"),
    ("code_mixed", "es", "La paciente con diabetes toma metformina dos veces al día.",
     "La paciente con diabetes toma metformina dos veces al día.", ["diabetes", "metformina"], "in_kg"),
    ("code_mixed", "en-es", "Se recomienda ibuprofeno para el dolor articular and rest.",
     "Se recomienda ibuprofeno para el dolor articular and rest.",
     ["ibuprofeno", "dolor", "articular"], "in_kg"),
    ("code_mixed", "en-es", "Prescribed amoxicilina for neumonia, fiebre persists.",
     "Prescribed amoxicilina for neumonía, fiebre persists.", ["amoxicilina", "fiebre"], "in_kg"),
    # --- correct domain-specific / multilingual sentences
    ("correct", "en", "Metformin is the first-line treatment for type 2 diabetes.",
     "Metformin is the first-line treatment for type 2 diabetes.", ["Metformin", "diabetes"], "in_kg"),
    ("correct", "en", "Atorvastatin lowers cholesterol and reduces the risk of heart attack.",
     "Atorvastatin lowers cholesterol and reduces the risk of heart attack.",
     ["Atorvastatin", "cholesterol"], "in_kg"),
    ("correct", "es", "El omeprazol alivia la acidez y el reflujo.",
     "El omeprazol alivia la acidez y el reflujo.", ["omeprazol", "acidez", "reflujo"], "in_kg"),
    ("correct", "en", "Cetirizine is an antihistamine used for allergies.",
     "Cetirizine is an antihistamine used for allergies.", ["Cetirizine", "antihistamine"], "in_kg"),
    # --- entities that are NOT in the knowledge graph
    ("not_in_kg", "en", "The patient was switched to Jardiance for glycemic control.",
     "The patient was switched to Jardiance for glycemic control.", ["Jardiance", "glycemic"], "not_in_kg"),
    ("not_in_kg", "en", "Ozempic injections were started last month.",
     "Ozempic injections were started last month.", ["Ozempic"], "not_in_kg"),
    ("not_in_kg", "en", "She was prescribed Keytrudda for lung cancer.",
     "She was prescribed Keytruda for lung cancer.", ["lung", "cancer"], "not_in_kg"),
    ("not_in_kg", "en", "Dapagliflozin was added for heart failure.",
     "Dapagliflozin was added for heart failure.", ["Dapagliflozin"], "not_in_kg"),
    ("not_in_kg", "en", "The patient received rituximab infusions every week.",
     "The patient received rituximab infusions every week.", ["rituximab"], "not_in_kg"),
]

# Small, disjoint development set used ONLY to tune the two KG weights
# (kappa, nu) - see evaluation/evaluate_task_b.py --tune
DEV = [
    ("domain_term", "en", "The patient takes metfromin for diabetes.",
     "The patient takes metformin for diabetes.", ["diabetes"], "in_kg"),
    ("ne_ambiguous", "en", "Zyrtek was taken for seasonal allergy.",
     "Zyrtec was taken for seasonal allergy.", ["allergy"], "in_kg"),
    ("ne_ambiguous", "en", "Xanex was prescribed for her anxiety.",
     "Xanax was prescribed for her anxiety.", ["anxiety"], "in_kg"),
    ("alias", "en", "Lipitorr was prescribed for high cholesterol.",
     "Lipitor was prescribed for high cholesterol.", ["cholesterol"], "in_kg"),
    ("domain_term", "en", "Ibuprofin relieved her joint pain.",
     "Ibuprofen relieved her joint pain.", ["joint", "pain"], "in_kg"),
    ("context_meaning", "en", "Biopsy of the ilium confirmed Crohn's disease.",
     "Biopsy of the ileum confirmed Crohn's disease.", ["Crohn's"], "in_kg"),
    ("domain_term", "en", "The patient complained of chest pian and palpitations.",
     "The patient complained of chest pain and palpitations.", ["palpitations"], "in_kg"),
    ("domain_term", "en", "Warfarin was continued for atrial fibrilation.",
     "Warfarin was continued for atrial fibrillation.", ["Warfarin", "atrial"], "in_kg"),
    ("code_mixed", "es", "La paciente toma ibuprofeno para la migrana.",
     "La paciente toma ibuprofeno para la migraña.", ["ibuprofeno"], "in_kg"),
    ("correct", "es", "El paciente tiene fiebre y tos desde ayer.",
     "El paciente tiene fiebre y tos desde ayer.", ["fiebre", "tos"], "in_kg"),
    ("correct", "en", "Patient denies fever, cough or wheezing.",
     "Patient denies fever, cough or wheezing.", ["fever", "cough", "wheezing"], "in_kg"),
    ("correct", "en", "Sumatriptan helps with migraine attacks.",
     "Sumatriptan helps with migraine attacks.", ["Sumatriptan", "migraine"], "in_kg"),
    ("not_in_kg", "en", "Eliquis was continued after the procedure.",
     "Eliquis was continued after the procedure.", ["Eliquis"], "not_in_kg"),
]


def annotation_for_tokens(tokens, words):
    """Return validated token-position annotations for named entities."""
    annotations, used = [], set()
    for word in words:
        for pos, token in enumerate(tokens):
            if pos not in used and token.casefold() == word.casefold():
                annotations.append({"position": pos, "token": token})
                used.add(pos)
                break
        else:
            raise ValueError(f"named entity {word!r} not found in {tokens}")
    return annotations


def build(entries=None, prefix="B"):
    out = []
    for i, (cat, lang, orig, exp, preserve, cov) in enumerate(entries or DATA, 1):
        to = [t.text for t in tokenize(orig)]
        te = [t.text for t in tokenize(exp)]
        if len(to) != len(te):
            raise ValueError(f"token mismatch {prefix}{i}: {to} vs {te}")
        errors = [{"position": k, "original": a, "expected": b}
                  for k, (a, b) in enumerate(zip(to, te)) if a != b]
        pres = []
        for w in preserve:
            if w not in to:
                raise ValueError(f"{prefix}{i}: preserve token {w!r} not in {to}")
            pres.append({"position": to.index(w), "token": w})
        record_id = f"{prefix}{i:02d}"
        ne = annotation_for_tokens(to, NAMED_ENTITIES.get(record_id, []))
        out.append({"id": record_id, "category": cat, "language": lang, "kg_coverage": cov,
                    "original": orig, "expected": exp, "errors": errors, "preserve": pres,
                    "named_entities": ne})
    return out


if __name__ == "__main__":
    recs = build()
    with open(os.path.join(HERE, "eval_task_b.json"), "w", encoding="utf-8") as fh:
        json.dump(recs, fh, indent=2, ensure_ascii=False)
    with open(os.path.join(HERE, "eval_task_b.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "category", "language", "kg_coverage", "original", "expected",
                    "errors", "preserve", "named_entities"])
        for r in recs:
            w.writerow([r["id"], r["category"], r["language"], r["kg_coverage"], r["original"],
                        r["expected"], "; ".join(f"{e['original']}->{e['expected']}" for e in r["errors"]),
                        "; ".join(p["token"] for p in r["preserve"]),
                        "; ".join(p["token"] for p in r["named_entities"])])
    print(f"wrote eval_task_b: {len(recs)} sentences, {sum(len(r['errors']) for r in recs)} errors, "
          f"{sum(len(r['preserve']) for r in recs)} protected terms, "
          f"{sum(len(r['named_entities']) for r in recs)} named entities")
    dev = build(DEV, "BD")
    with open(os.path.join(HERE, "dev_task_b.json"), "w", encoding="utf-8") as fh:
        json.dump(dev, fh, indent=2, ensure_ascii=False)
    print(f"wrote dev_task_b: {len(dev)} sentences")
