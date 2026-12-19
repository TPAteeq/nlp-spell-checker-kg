"""Build report/Code_and_Output.html (and .pdf with Chrome): every source file plus
the console output of the evaluation scripts (results/console/*.log).

    python report/make_code_listing.py [path-to-chrome]
"""
import html
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHROME = sys.argv[1] if len(sys.argv) > 1 else "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
CODE = ["app.py", "setup_resources.py", "run_all.sh", "requirements.txt",
        "speller/tokenizer.py", "speller/edit_distance.py", "speller/resources.py",
        "speller/checker.py", "speller/baseline.py",
        "kg/build_kg.py", "kg/knowledge_graph.py", "kg/kg_checker.py",
        "data/build_task_a_datasets.py", "data/build_task_b_dataset.py",
        "evaluation/common.py", "evaluation/metrics.py", "evaluation/tune_weights.py",
        "evaluation/evaluate_task_a.py", "evaluation/evaluate_task_b.py",
        "evaluation/perturbation.py", "evaluation/make_figures.py",
        "templates/index.html", "static/app.js", "static/style.css",
        "screenshots/take_screenshots.py"]
OUTPUT = [("Task A: baseline vs intelligent checker", "results/console/task_a.log",
           "python evaluation/evaluate_task_a.py"),
          ("Task B: Task A as-is vs Strategy 1 vs Strategy 2 (35 sentences)", "results/console/task_b.log",
           "python evaluation/evaluate_task_b.py"),
          ("Task B: second test set (25 sentences)", "results/console/task_b_indep.log",
           "python evaluation/evaluate_task_b.py --dataset independent_task_b.json --tag task_b_independent"),
          ("Task B: knowledge-graph perturbation experiment", "results/console/perturb.log",
           "python evaluation/perturbation.py")]
FIGS = [("Task A metrics", "results/task_a_metrics.png"), ("Task B metrics", "results/task_b_metrics.png"),
        ("Web app, Task A", "screenshots/01_task_a_intelligent.png"),
        ("Web app, Strategy 2 with the knowledge graph", "screenshots/07_task_b_strategy2_kg.png"),
        ("Run on BITS Prayogshala", "screenshots/virtual_lab/05_task_a_evaluation.jpg")]


def read(p):
    with open(os.path.join(ROOT, p), encoding="utf-8") as fh:
        return fh.read()


def main():
    toc, body = [], []
    for k, p in enumerate(CODE, 1):
        toc.append(f'<li><a href="#c{k}">{p}</a></li>')
        body.append(f'<h2 id="c{k}">{k}. {p}</h2><pre>{html.escape(read(p))}</pre>')
    out = []
    for k, (title, p, cmd) in enumerate(OUTPUT, 1):
        out.append(f'<h2>{title}</h2><p><code>$ {html.escape(cmd)}</code></p><pre>{html.escape(read(p))}</pre>')
    for title, p in FIGS:
        out.append(f'<h3>{title}</h3><img src="../{p}" alt="{title}">')
    page = f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<title>NLP Applications Assignment 1 (PS5): code and output</title>
<style>body{{font-family:Helvetica,Arial,sans-serif;margin:24px;color:#1a202c}}
h1{{font-size:22px}} h2{{font-size:15px;margin-top:28px;border-bottom:1px solid #cbd2d9;page-break-after:avoid}}
pre{{font:9px/1.35 Menlo,Consolas,monospace;white-space:pre-wrap;word-break:break-word;background:#f7f9fb;
padding:8px;border:1px solid #e4e7eb}} img{{max-width:100%;border:1px solid #e4e7eb;margin:6px 0 18px}}
.part{{page-break-before:always}}</style></head><body>
<h1>NLP Applications, Assignment 1 (PS5): Intelligent spell checker with KG-assisted multilingual correction</h1>
<p>Group 68: Mohammed Ateequddin (2025ab05144), Mohammed Nihal Shareef (2025aa05953), Md Shakeeb Ashraf (2025aa05144), Mondeddu Radhika (2025ab05301).</p><p>Source code and the output it produces. Repository: https://github.com/TPAteeq/nlp-spell-checker-kg</p>
<h2>Part 1: source code</h2><ol>{''.join(toc)}</ol>
{''.join(body)}
<div class="part"><h1>Part 2: output</h1>{''.join(out)}</div></body></html>"""
    dst = os.path.join(ROOT, "report", "Code_and_Output.html")
    with open(dst, "w", encoding="utf-8") as fh:
        fh.write(page)
    print("wrote", dst)
    if os.path.exists(CHROME):
        pdf = dst[:-4] + "pdf"
        subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        f"--print-to-pdf={pdf}", "file://" + dst], check=True, capture_output=True, timeout=180)
        print("wrote", pdf)


if __name__ == "__main__":
    main()
