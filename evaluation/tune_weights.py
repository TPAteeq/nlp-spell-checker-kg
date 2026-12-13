"""Grid search of the ranking parameters on the DEVELOPMENT set only.

Objective (counts over dev tokens):
    J = corrected_errors - 1.5 * false_changes + 0.25 * (TP - FP)
False changes of correct words are penalised more than missed corrections,
because silently corrupting correct text (incl. names/terminology) is worse
for users than leaving an error for them to fix.

    python evaluation/tune_weights.py
"""
import itertools
import time

from common import load, save_json, fmt
from speller import IntelligentSpellChecker
from evaluation.metrics import evaluate

GRID = dict(
    beta=[2.0, 3.0, 4.0],
    lam=[0.5, 1.0, 1.5],
    mu=[0.0, 0.3, 0.6],
    rw_bias=[1.0, 2.0, 3.0, 4.0],
    rw_conf_cost=[0.0, 0.5, 1.0],
    rw_edit_penalty=[0.5, 1.5, 3.0],
    tau=[0.35, 0.5, 0.65],
)


def objective(s):
    return s["corrected"] - 1.5 * s["false_changes"] + 0.25 * (s["tp"] - s["fp"])


def main():
    dev = load("dev_task_a.json")
    chk = IntelligentSpellChecker()
    keys = list(GRID)
    rows, best = [], None
    t0 = time.time()
    for values in itertools.product(*(GRID[k] for k in keys)):
        chk.params.update(dict(zip(keys, values)))
        res = [chk.check(r["original"]) for r in dev]
        s, _ = evaluate(dev, res)
        j = objective(s)
        rows.append({**dict(zip(keys, values)), "J": j, **{k: s[k] for k in (
            "detection_f1", "correction_accuracy", "false_correction_rate")}})
        if best is None or j > best[0] or (j == best[0] and s["detection_f1"] > best[2]["detection_f1"]):
            best = (j, dict(zip(keys, values)), s)
    print(f"{len(rows)} configurations in {time.time()-t0:.0f}s")
    print("best params:", best[1])
    print("dev:", fmt(best[2]))
    rows.sort(key=lambda r: -r["J"])
    save_json({"objective": "corrected - 1.5*false_changes + 0.25*(TP-FP)",
               "best_params": best[1], "best_dev_summary": best[2], "top20": rows[:20]},
              "tuning_task_a.json")


if __name__ == "__main__":
    main()
