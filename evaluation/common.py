"""Shared helpers for the evaluation scripts."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
DATA = os.path.join(ROOT, "data")
RESULTS = os.path.join(ROOT, "results")
os.makedirs(RESULTS, exist_ok=True)


def load(name):
    with open(os.path.join(DATA, name), encoding="utf-8") as fh:
        return json.load(fh)


def save_json(obj, name):
    with open(os.path.join(RESULTS, name), "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False)


def fmt(summary):
    return (f"P={summary['detection_precision']:.3f} R={summary['detection_recall']:.3f} "
            f"F1={summary['detection_f1']:.3f} CorrAcc={summary['correction_accuracy']:.3f} "
            f"FCR={summary['false_correction_rate']:.3f} SentAcc={summary['sentence_accuracy']:.3f}")
