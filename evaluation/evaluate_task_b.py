"""Task B evaluation: Task A checker as-is vs Strategy 1 vs Strategy 2 (KG).

    python evaluation/evaluate_task_b.py          # evaluate on data/eval_task_b.json
    python evaluation/evaluate_task_b.py --tune   # tune kappa/nu on data/dev_task_b.json

Metrics (word tokens):
  Correction accuracy          = gold errors whose output equals the expected word / gold errors
  False correction rate        = correct tokens changed by the system / correct tokens
  Named-entity preservation    = correctly written named entities left unchanged /
                                 correctly written named entities (`named_entities`
                                 minus the mentions that are gold errors)
  Entity correction accuracy   = misspelled / mixed-up named entities restored to the
                                 expected form / misspelled or mixed-up named entities
  Protected-term preservation  = labelled domain / multilingual terms left unchanged /
                                 total labelled protected terms (`preserve`)
  Detection P / R / F1         = as in Task A (evaluation/metrics.py)
"""
import argparse
import csv
import itertools
import os

from common import load, save_json, RESULTS
from speller import IntelligentSpellChecker
from speller.tokenizer import tokenize
from evaluation.metrics import evaluate, system_output
from kg.kg_checker import MultilingualSpellChecker, KGSpellChecker


def preservation_metric(records, results, field):
    """Preservation rate for one explicitly annotated token group.

    Mentions that are gold errors are skipped: changing "Celebex" to "Celebrex"
    is the wanted behaviour, not a lost entity. entity_correction() scores those.
    """
    kept = total = 0
    for rec, res in zip(records, results):
        _, out = system_output(rec, res)
        original = [t.text for t in tokenize(rec["original"])]
        gold = {e["position"] for e in rec["errors"]}
        for item in rec.get(field, []):
            pos = item["position"]
            if pos < 0 or pos >= len(original) or pos >= len(out):
                raise ValueError(f"{rec['id']}: invalid {field} token position {pos}")
            if original[pos].casefold() != item["token"].casefold():
                raise ValueError(f"{rec['id']}: {field} annotation does not match token at {pos}")
            if pos in gold:
                continue
            total += 1
            kept += out[pos].casefold() == original[pos].casefold()
    return kept / total if total else 1.0, kept, total


def entity_correction(records, results):
    """Share of misspelled / mixed-up named entities restored to the expected form."""
    fixed = total = 0
    for rec, res in zip(records, results):
        _, out = system_output(rec, res)
        gold = {e["position"]: e["expected"] for e in rec["errors"]}
        for item in rec.get("named_entities", []):
            if item["position"] in gold:
                total += 1
                fixed += out[item["position"]].casefold() == gold[item["position"]].casefold()
    return fixed / total if total else 1.0, fixed, total


def ne_preservation(records, results):
    """Strict clinical named-entity preservation; reads only named_entities."""
    return preservation_metric(records, results, "named_entities")


def protected_term_preservation(records, results):
    """Broader preservation of domain and multilingual terms in `preserve`."""
    return preservation_metric(records, results, "preserve")


def score(records, results):
    s, per = evaluate(records, results)
    ne_rate, ne_kept, ne_total = ne_preservation(records, results)
    pt_rate, pt_kept, pt_total = protected_term_preservation(records, results)
    ec_rate, ec_fixed, ec_total = entity_correction(records, results)
    s.update({"ne_preservation_rate": ne_rate, "ne_kept": ne_kept, "ne_total": ne_total,
              "entity_correction_accuracy": ec_rate,
              "entity_errors_fixed": ec_fixed, "entity_errors_total": ec_total,
              "protected_term_preservation_rate": pt_rate,
              "protected_terms_kept": pt_kept, "protected_terms_total": pt_total})
    return s, per


def describe_issue(issue, top=4):
    """Compact record of one decision (candidates, scores, KG evidence)."""
    return {
        "token": issue["original"], "error_type": issue["error_type"],
        "recommended": issue["suggestion"], "action": issue["action"],
        "confidence": issue["confidence"],
        "context_entities": issue.get("context_entities", []),
        "candidates": [{
            "word": c["word"], "lexical_similarity": c["lexical_similarity"],
            "context_score": c["context_score"], "context_logprob": c["context_logprob"],
            "kg_entities": c.get("extra", {}).get("kg_entities", []),
            "kg_relatedness": c.get("extra", {}).get("kg_relatedness", 0),
            "kg_score": c.get("extra", {}).get("kg_score", 0),
            "kg_evidence": c.get("extra", {}).get("kg_evidence", []),
            "final_score": c["final_score"]} for c in issue["candidates"][:top]],
    }


def tune():
    dev = load("dev_task_b.json")
    rows = []
    chk = KGSpellChecker()
    for kappa, nu in itertools.product([0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [0.0, 0.5, 1.0, 1.5]):
        chk.params.update(kappa=kappa, nu=nu)
        res = [chk.check(r["original"]) for r in dev]
        s, _ = score(dev, res)
        j = s["corrected"] - 1.5 * s["false_changes"] - 1.0 * (s["ne_total"] - s["ne_kept"])
        rows.append({"kappa": kappa, "nu": nu, "J": j, "correction_accuracy": s["correction_accuracy"],
                     "false_correction_rate": s["false_correction_rate"],
                     "ne_preservation_rate": s["ne_preservation_rate"]})
        print(rows[-1])
    best = max(rows, key=lambda r: (r["J"], -r["nu"], -r["kappa"]))   # ties: least membership bias
    print("best:", best)
    save_json({"objective": "corrected - 1.5*false_changes - 1.0*named_entities_changed",
               "grid": rows, "best": best}, "tuning_task_b.json")


def main(dataset_name="eval_task_b.json", output_tag="task_b"):
    import json
    # KGSpellChecker.KG_PARAMS is the frozen configuration selected from the
    # development-set tuning run. Do not silently load a stale tuning artifact:
    # it may belong to an earlier code/dataset version. Print the active values
    # so every evaluation log records exactly which configuration was used.
    print("KG parameters:", {k: KGSpellChecker.KG_PARAMS[k] for k in ("kappa", "nu")})
    data = load(dataset_name)
    systems = {
        "taskA_as_is": IntelligentSpellChecker(),
        "strategy1_lexical_context": MultilingualSpellChecker(),
        "strategy2_kg": KGSpellChecker(),
    }
    summary, details, outputs = {}, {}, {}
    for name, chk in systems.items():
        results = [chk.check(r["original"]) for r in data]
        s, per = score(data, results)
        cats = {}
        for cat in sorted({r["category"] for r in data}):
            idx = [i for i, r in enumerate(data) if r["category"] == cat]
            cs, _ = score([data[i] for i in idx], [results[i] for i in idx])
            cats[cat] = {k: cs[k] for k in ("correction_accuracy", "false_correction_rate",
                                             "ne_preservation_rate", "protected_term_preservation_rate", "gold_errors", "corrected")}
        summary[name] = {"overall": s, "by_category": cats}
        outputs[name] = per
        details[name] = [{"id": r["id"], "category": r["category"], "language": r["language"],
                          "original": r["original"], "expected": r["expected"],
                          "output": res["corrected_text"],
                          "expected_corrections": [f"{e['original']}->{e['expected']}" for e in r["errors"]],
                          "decisions": [describe_issue(i) for i in res["issues"]],
                          "kg_mentions": res.get("kg_mentions", {})}
                         for r, res in zip(data, results)]
        print(f"{name:28s} CorrAcc={s['correction_accuracy']:.3f}  FCR={s['false_correction_rate']:.3f}  "
              f"NEPres={s['ne_preservation_rate']:.3f}  P={s['detection_precision']:.3f} "
              f"R={s['detection_recall']:.3f} F1={s['detection_f1']:.3f}  SentAcc={s['sentence_accuracy']:.3f}")

    save_json(summary, f"{output_tag}_summary.json")
    save_json(details, f"{output_tag}_details.json")
    with open(os.path.join(RESULTS, f"{output_tag}_per_sentence.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "category", "language", "original", "expected",
                    "taskA_output", "S1_output", "S2_output", "S1_exact", "S2_exact"])
        for a, b, c, r in zip(outputs["taskA_as_is"], outputs["strategy1_lexical_context"],
                              outputs["strategy2_kg"], data):
            w.writerow([r["id"], r["category"], r["language"], r["original"], r["expected"],
                        a["output"], b["output"], c["output"], b["exact"], c["exact"]])

    print("\nPer category (S1 -> S2) correction accuracy | NE preservation")
    for cat, c2 in summary["strategy2_kg"]["by_category"].items():
        c1 = summary["strategy1_lexical_context"]["by_category"][cat]
        print(f"  {cat:16s} {c1['correction_accuracy']:.2f} -> {c2['correction_accuracy']:.2f}   |"
              f" {c1['ne_preservation_rate']:.2f} -> {c2['ne_preservation_rate']:.2f}")
    print("\nSentences S2 got wrong:")
    for p, r in zip(outputs["strategy2_kg"], data):
        if not p["exact"]:
            print(f"  {p['id']} [{p['category']}] {p['output']}\n        expected: {p['expected']}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
        metrics = ["correction_accuracy", "false_correction_rate", "ne_preservation_rate", "protected_term_preservation_rate", "detection_f1"]
        names = list(systems)
        x = np.arange(len(metrics))
        fig, ax = plt.subplots(figsize=(10, 4))
        for k, (n, col) in enumerate(zip(names, ["#cbd2d9", "#9aa5b1", "#2b6cb0"])):
            bars = ax.bar(x + (k - 1) * 0.27, [summary[n]["overall"][m] for m in metrics], 0.27,
                          label=n, color=col)
            ax.bar_label(bars, fmt="%.2f", fontsize=7)
        ax.set_xticks(x, ["Correction acc.", "False corr. rate", "NE preservation", "Protected terms", "Detection F1"])
        ax.set_ylim(0, 1.12)
        ax.set_title(f"Task B (healthcare, EN+ES, {len(data)} sentences, {dataset_name})")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(RESULTS, f"{output_tag}_metrics.png"), dpi=150)
    except Exception as e:
        print("plot skipped:", e)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--dataset", default="eval_task_b.json",
                    help="Dataset filename inside data/ (e.g. independent_task_b.json)")
    ap.add_argument("--tag", default="task_b",
                    help="Prefix for result files; prevents overwriting prior results")
    args = ap.parse_args()
    if args.tune:
        tune()
    else:
        main(args.dataset, args.tag)
