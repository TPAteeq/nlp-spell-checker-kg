"""Knowledge-graph perturbation experiment (Task B).

For each test case the KG-assisted checker is run on the original graph and
on a perturbed copy (relation removed, alias/multilingual label removed,
entity removed, or an incorrect relation injected). Candidate ranking scores,
KG evidence and the recommendation are recorded before and after.

    python evaluation/perturbation.py
"""
import os

from common import load, save_json, RESULTS
from kg.kg_checker import KGSpellChecker
from kg.knowledge_graph import load_kg

KG = load_kg()

EXPERIMENTS = [
    dict(case="B06", token="Celebex", kind="remove relation",
         change="celecoxib -TREATS-> arthritis removed",
         kg=lambda: KG.without_edge("celecoxib", "TREATS", "arthritis")),
    dict(case="B07", token="Celexia", kind="remove relation",
         change="citalopram -TREATS-> depression removed",
         kg=lambda: KG.without_edge("citalopram", "TREATS", "depression")),
    dict(case="B08", token="Lamictel", kind="incorrect relation",
         change="lamotrigine -TREATS-> epilepsy removed AND wrong edge terbinafine -TREATS-> epilepsy added",
         kg=lambda: KG.without_edge("lamotrigine", "TREATS", "epilepsy").with_edge("terbinafine", "TREATS", "epilepsy")),
    dict(case="B19", token="Acetaminophin", kind="remove alias",
         change="English alias 'acetaminophen' removed from paracetamol",
         kg=lambda: KG.without_label("paracetamol", "acetaminophen")),
    dict(case="B22", token="cabesa", kind="remove multilingual label",
         change="Spanish label 'dolor de cabeza' removed from headache",
         kg=lambda: KG.without_label("headache", "dolor de cabeza")),
    dict(case="B29", token="reflujo", kind="remove multilingual label",
         change="Spanish label 'reflujo' removed from GERD",
         kg=lambda: KG.without_label("gerd", "reflujo")),
    dict(case="B10", token="Hydroxizine", kind="remove entity",
         change="entity hydroxyzine (and its relations) removed",
         kg=lambda: KG.without_entity("hydroxyzine")),
    dict(case="B06", token="Celebex", kind="incorrect relation",
         change="celecoxib -TREATS-> arthritis removed AND wrong edge fosphenytoin (Cerebyx) -TREATS-> arthritis added",
         kg=lambda: KG.without_edge("celecoxib", "TREATS", "arthritis").with_edge("fosphenytoin", "TREATS", "arthritis")),
    dict(case="B11", token="Hydralazene", kind="incorrect relation",
         change="wrong edge hydroxyzine -TREATS-> hypertension added",
         kg=lambda: KG.with_edge("hydroxyzine", "TREATS", "hypertension")),
]


def snapshot(chk, sentence, token):
    res = chk.check(sentence)
    issue = next((i for i in res["issues"] if i["original"] == token), None)
    protected = next((p["reason"] for p in res["protected"] if p["token"] == token), None)
    if issue is None:
        return {"output": res["corrected_text"], "recommendation": token,
                "status": "protected: " + protected if protected else "not flagged", "candidates": []}
    return {"output": res["corrected_text"],
            "recommendation": issue["suggestion"] if issue["action"] == "correct" else token,
            "status": f"{issue['error_type']} / {issue['action']} (conf {issue['confidence']:.2f})",
            "context_entities": issue.get("context_entities", []),
            "candidates": [{"word": c["word"], "final_score": c["final_score"],
                            "lexical_similarity": c["lexical_similarity"],
                            "context_score": c["context_score"],
                            "kg_score": c.get("extra", {}).get("kg_score", 0),
                            "kg_evidence": c.get("extra", {}).get("kg_evidence", [])}
                           for c in issue["candidates"][:4]]}


def main():
    data = {r["id"]: r for r in load("eval_task_b.json")}
    chk = KGSpellChecker()
    rows = []
    for ex in EXPERIMENTS:
        rec = data[ex["case"]]
        exp_tok = next((e["expected"] for e in rec["errors"] if e["original"] == ex["token"]), ex["token"])
        chk.set_kg(KG)
        before = snapshot(chk, rec["original"], ex["token"])
        chk.set_kg(ex["kg"]())
        after = snapshot(chk, rec["original"], ex["token"])
        chk.set_kg(KG)
        row = {"case": ex["case"], "sentence": rec["original"], "token": ex["token"],
               "expected": exp_tok, "perturbation": ex["kind"], "change": ex["change"],
               "before": before, "after": after,
               "correct_before": before["recommendation"].lower() == exp_tok.lower(),
               "correct_after": after["recommendation"].lower() == exp_tok.lower()}
        rows.append(row)
        print(f"\n{ex['case']} {ex['token']!r} (expected {exp_tok!r}) - {ex['change']}")
        for tag, snap in (("before", before), ("after ", after)):
            cands = ", ".join(f"{c['word']}={c['final_score']:.3f}(kg {c['kg_score']:.1f})"
                              for c in snap["candidates"])
            print(f"  {tag}: -> {snap['recommendation']!r:16} [{snap['status']}] {cands}")
    save_json(rows, "task_b_perturbation.json")

    with open(os.path.join(RESULTS, "task_b_perturbation.md"), "w", encoding="utf-8") as fh:
        fh.write("| Case | Token | Expected | Perturbation | Before: recommendation (top score) | "
                 "After: recommendation (top score) | Effect |\n|---|---|---|---|---|---|---|\n")
        for r in rows:
            def top(s):
                c = s["candidates"][0] if s["candidates"] else None
                return f"{s['recommendation']} ({c['final_score']:.2f})" if c else f"{s['recommendation']} ({s['status']})"
            eff = ("unchanged" if r["correct_before"] == r["correct_after"] and
                   r["before"]["recommendation"] == r["after"]["recommendation"]
                   else ("now wrong" if r["correct_before"] and not r["correct_after"]
                         else "now right" if r["correct_after"] and not r["correct_before"] else "changed"))
            fh.write(f"| {r['case']} | {r['token']} | {r['expected']} | {r['change']} | "
                     f"{top(r['before'])} | {top(r['after'])} | {eff} |\n")
    print("\nwrote results/task_b_perturbation.json and .md")


if __name__ == "__main__":
    main()
