"""Task A evaluation: intelligent checker vs. dictionary/edit-distance baseline
on the held-out set data/eval_task_a.json.

    python evaluation/evaluate_task_a.py

Writes results/task_a_summary.json, results/task_a_per_sentence.csv,
results/task_a_details.json and results/task_a_metrics.png
"""
import csv
import os

from common import load, save_json, fmt, RESULTS
from speller import IntelligentSpellChecker, BaselineSpellChecker
from evaluation.metrics import evaluate

METRICS = ["detection_precision", "detection_recall", "detection_f1",
           "correction_accuracy", "false_correction_rate"]


def check_tuned_defaults():
    """Warn if the checker defaults differ from the best dev-set parameters."""
    import json
    path = os.path.join(RESULTS, "tuning_task_a.json")
    if os.path.exists(path):
        best = json.load(open(path))["best_params"]
        diff = {k: (IntelligentSpellChecker.DEFAULTS[k], v) for k, v in best.items()
                if IntelligentSpellChecker.DEFAULTS.get(k) != v}
        if diff:
            print("WARNING: checker defaults differ from tuned values (default, tuned):", diff)


def main():
    check_tuned_defaults()
    data = load("eval_task_a.json")
    systems = {"baseline": BaselineSpellChecker(), "intelligent": IntelligentSpellChecker()}
    summary, details, per_rows = {}, {}, {}
    for name, chk in systems.items():
        results = [chk.check(r["original"]) for r in data]
        s, per = evaluate(data, results)
        cats = {}
        for cat in sorted({r["category"] for r in data}):
            idx = [i for i, r in enumerate(data) if r["category"] == cat]
            cs, _ = evaluate([data[i] for i in idx], [results[i] for i in idx])
            cats[cat] = cs
        summary[name] = {"overall": s, "by_category": cats}
        details[name] = [{"id": r["id"], "original": r["original"], "expected": r["expected"],
                          "output": res["corrected_text"], "issues": res["issues"],
                          "protected": res.get("protected", [])}
                         for r, res in zip(data, results)]
        per_rows[name] = per
        print(f"{name:12s} {fmt(s)}")

    save_json(summary, "task_a_summary.json")
    save_json(details, "task_a_details.json")
    with open(os.path.join(RESULTS, "task_a_per_sentence.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "category", "original", "expected", "baseline_output", "baseline_exact",
                    "intelligent_output", "intelligent_exact"])
        for b, i in zip(per_rows["baseline"], per_rows["intelligent"]):
            w.writerow([b["id"], b["category"], b["original"], b["expected"],
                        b["output"], b["exact"], i["output"], i["exact"]])

    print("\nPer-category (baseline -> intelligent): correction accuracy / false correction rate")
    for cat, cs in summary["intelligent"]["by_category"].items():
        bs = summary["baseline"]["by_category"][cat]
        print(f"  {cat:14s} CorrAcc {bs['correction_accuracy']:.2f} -> {cs['correction_accuracy']:.2f}"
              f"   FCR {bs['false_correction_rate']:.3f} -> {cs['false_correction_rate']:.3f}"
              f"   F1 {bs['detection_f1']:.2f} -> {cs['detection_f1']:.2f}")

    print("\nSentences the intelligent checker got wrong:")
    for p in per_rows["intelligent"]:
        if not p["exact"]:
            print(f"  {p['id']} [{p['category']}] {p['output']}\n        expected: {p['expected']}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
        x = np.arange(len(METRICS))
        fig, ax = plt.subplots(figsize=(9, 4))
        for k, (name, color) in enumerate([("baseline", "#9aa5b1"), ("intelligent", "#2b6cb0")]):
            vals = [summary[name]["overall"][m] for m in METRICS]
            bars = ax.bar(x + (k - 0.5) * 0.38, vals, 0.38, label=name, color=color)
            ax.bar_label(bars, fmt="%.2f", fontsize=8)
        ax.set_xticks(x, ["Precision", "Recall", "F1", "Correction acc.", "False corr. rate"])
        ax.set_ylim(0, 1.1)
        ax.set_title("Task A: baseline vs intelligent spell checker (held-out set, 48 sentences)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(RESULTS, "task_a_metrics.png"), dpi=150)
    except Exception as e:  # plotting is optional
        print("plot skipped:", e)


if __name__ == "__main__":
    main()
