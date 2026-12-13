"""Token-level evaluation metrics for spell checkers.

Notation (word tokens only; punctuation is ignored):
  G  = set of gold error positions (original token != expected token)
  F  = set of positions flagged by the system (any issue, corrected or not)
  C  = set of positions the system changed in its output
  N  = set of word positions that are NOT errors (correct tokens)

  Detection precision  P = |F & G| / |F|
  Detection recall     R = |F & G| / |G|
  Detection F1           = 2PR / (P + R)
  Correction accuracy    = |{g in G : output[g] == expected[g]}| / |G|
                           (an error counts only if it is detected AND fixed
                            with exactly the expected word, case-insensitive)
  False correction rate  = |C & N| / |N|
                           (share of correct words that the system changed)
  Sentence accuracy      = sentences whose whole output equals the expected
                           sentence / all sentences
"""
from speller.tokenizer import tokenize


def system_output(record, result):
    """Return (flagged_positions, output_tokens) for one checker result."""
    toks = [t.text for t in tokenize(record["original"])]
    flagged, out = set(), list(toks)
    for issue in result["issues"]:
        flagged.add(issue["index"])
        if issue["action"] == "correct" and issue.get("suggestion"):
            out[issue["index"]] = issue["suggestion"]
    return flagged, out


def evaluate(records, results):
    tp = fp = fn = 0
    gold_total = fixed = 0
    neg_total = false_changes = 0
    sent_ok = 0
    per_sentence = []
    for rec, res in zip(records, results):
        toks = tokenize(rec["original"])
        exp = [t.text for t in tokenize(rec["expected"])]
        words = {t.index for t in toks if t.is_word}
        gold = {e["position"] for e in rec["errors"]}
        flagged, out = system_output(rec, res)
        flagged &= words
        changed = {i for i in words if out[i] != toks[i].text}
        s_tp, s_fp, s_fn = len(flagged & gold), len(flagged - gold), len(gold - flagged)
        s_fix = sum(1 for g in gold if out[g].lower() == exp[g].lower())
        neg = words - gold
        s_false = len(changed & neg)
        tp, fp, fn = tp + s_tp, fp + s_fp, fn + s_fn
        gold_total += len(gold)
        fixed += s_fix
        neg_total += len(neg)
        false_changes += s_false
        ok = all(out[i].lower() == exp[i].lower() for i in words)
        sent_ok += ok
        per_sentence.append({
            "id": rec["id"], "category": rec["category"], "original": rec["original"],
            "expected": rec["expected"], "output": res["corrected_text"],
            "tp": s_tp, "fp": s_fp, "fn": s_fn, "fixed": s_fix, "gold": len(gold),
            "false_changes": s_false, "exact": ok})
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    summary = {
        "detection_precision": p, "detection_recall": r, "detection_f1": f1,
        "correction_accuracy": fixed / gold_total if gold_total else 0.0,
        "false_correction_rate": false_changes / neg_total if neg_total else 0.0,
        "sentence_accuracy": sent_ok / len(records) if records else 0.0,
        "tp": tp, "fp": fp, "fn": fn, "gold_errors": gold_total, "corrected": fixed,
        "correct_tokens": neg_total, "false_changes": false_changes,
        "sentences": len(records),
    }
    return summary, per_sentence
