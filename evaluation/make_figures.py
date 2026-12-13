"""Figures for the report: proposed architecture workflow + KG views.

    python evaluation/make_figures.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

from common import RESULTS  # noqa: E402
from kg.knowledge_graph import load_kg  # noqa: E402

FIG_DIR = os.path.join(os.path.dirname(RESULTS), "report", "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def box(ax, x, y, w, h, text, color, fs=8.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=color, ec="#2d3748", lw=1.0))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", wrap=True)


def arrow(ax, x1, y1, x2, y2, text="", color="#2d3748", style="-|>", ls="-"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle=style, color=color, lw=1.3, linestyle=ls))
    if text:
        ax.text((x1 + x2) / 2 + 0.05, (y1 + y2) / 2, text, fontsize=7, color=color, va="center")


def architecture():
    fig, ax = plt.subplots(figsize=(15, 9.5))
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 9.5)
    ax.axis("off")
    C_PRE, C_DET, C_KG, C_RANK, C_DEC, C_FB = "#e2e8f0", "#fed7d7", "#c6f6d5", "#bee3f8", "#fefcbf", "#e9d8fd"

    box(ax, 0.2, 7.9, 2.4, 1.0, "Input text\n(EN / ES / code-mixed)", "#ffffff", bold=True)
    box(ax, 3.0, 7.9, 3.0, 1.0, "1. Pre-processing\nspan tokenisation, sentence split,\nUnicode/accent normalisation", C_PRE)
    box(ax, 6.4, 7.9, 3.2, 1.0, "2. Language identification\ntoken-level (lexicon membership,\ndiacritics) + local majority vote", C_PRE)
    box(ax, 10.0, 7.9, 4.8, 1.0, "3. Named-entity recognition & entity linking\nlongest-match over multilingual KG labels/aliases\n(accent-insensitive) + fuzzy linking of near-misses", C_KG)

    box(ax, 0.2, 5.9, 3.6, 1.3, "4. Protection filter\nabbreviations, URLs, numbers, mixed case,\ndomain lexicon, gazetteer proper nouns,\nlinked KG entities", C_DET)
    box(ax, 4.2, 5.9, 3.4, 1.3, "5. Spelling-error detection\nnon-word: not in EN/ES lexicon\nreal-word: confusion sets / ED-1\nentity confusion: KG look-alikes", C_DET)
    box(ax, 8.0, 5.9, 3.0, 1.3, "6. Candidate generation\nDamerau-Levenshtein ED<=2\nMetaphone phonetic keys\nKG labels/aliases (all langs)", C_RANK)
    box(ax, 11.4, 5.9, 3.4, 1.3, "Knowledge graph retrieval\nentities, multilingual labels,\naliases, relations (TREATS,\nSYMPTOM_OF, AFFECTS, PART_OF ...)", C_KG)

    box(ax, 2.2, 3.4, 10.6, 1.7,
        "7. Candidate ranking (log-linear noisy channel)\n"
        "score(c) = -beta*d_w(x,c) + gamma*phon(x,c) + lam*log P_LM(context|c) + mu*log P(c)\n"
        "            + kappa*rel_KG(c, linked context entities) + nu*[c in KG] - lang_switch_penalty\n"
        "lexical: weighted DL      contextual: Kneser-Ney trigram per language (pluggable: masked LM)      graph: path-based relatedness",
        C_RANK, fs=9)

    box(ax, 0.2, 1.0, 4.4, 1.6, "8. Confidence-based decision\nposterior = softmax(score)\n>= tau  -> auto-correct\n< tau   -> keep original, show candidates\nKG conflict / not in KG -> ask user", C_DEC)
    box(ax, 5.0, 1.0, 4.4, 1.6, "Web UI / API output\nhighlighted errors, ranked candidates,\nscore breakdown, KG evidence path,\noriginal vs corrected text", "#ffffff")
    box(ax, 9.8, 1.0, 5.0, 1.6, "9. User feedback loop\naccept / reject / choose alternative\n-> user dictionary, KG alias proposals,\nre-weighting (kappa, tau) from logged decisions", C_FB)

    arrow(ax, 2.6, 8.4, 3.0, 8.4)
    arrow(ax, 6.0, 8.4, 6.4, 8.4)
    arrow(ax, 9.6, 8.4, 10.0, 8.4)
    arrow(ax, 12.4, 7.9, 13.1, 7.2, "linked\nentities")
    arrow(ax, 8.0, 7.9, 2.0, 7.2)
    arrow(ax, 3.8, 6.55, 4.2, 6.55)
    arrow(ax, 7.6, 6.55, 8.0, 6.55)
    arrow(ax, 11.4, 6.55, 11.0, 6.55, "KG labels")
    arrow(ax, 9.5, 5.9, 8.0, 5.1)
    arrow(ax, 13.1, 5.9, 11.5, 5.1, "relations /\ncontext entities")
    arrow(ax, 4.0, 3.4, 2.4, 2.6)
    arrow(ax, 4.6, 1.8, 5.0, 1.8)
    arrow(ax, 9.4, 1.8, 9.8, 1.8)
    arrow(ax, 12.3, 2.6, 12.3, 3.4, "", "#6b46c1", ls="--")
    arrow(ax, 14.6, 2.6, 14.6, 5.9, "curated\nupdates", "#6b46c1", ls="--")
    ax.text(0.2, 0.4, "Solid arrows: processing flow.  Dashed arrows: feedback into ranking weights and KG maintenance.  "
            "Green: knowledge-graph components; blue: candidate generation/ranking; red: detection; yellow: decision.",
            fontsize=8, color="#4a5568")
    ax.set_title("Proposed architecture: knowledge-graph-assisted multilingual spell checking", fontsize=13)
    fig.tight_layout()
    path = os.path.join(FIG_DIR, "architecture.png")
    fig.savefig(path, dpi=150)
    print("saved", path)


def kg_views():
    kg = load_kg()
    kg.draw(os.path.join(FIG_DIR, "kg_full.png"))
    examples = {
        "kg_lookalike_drugs.png": ["celecoxib", "citalopram", "fosphenytoin", "arthritis", "depression",
                                   "epilepsy", "joint_pain", "nsaid", "antidepressant", "anticonvulsant",
                                   "lamotrigine", "terbinafine", "fungal_infection", "joints"],
        "kg_ileum_ilium.png": ["ileum", "ilium", "small_intestine", "pelvis", "crohns", "pelvic_fracture",
                               "colonoscopy", "chest_xray", "pain", "bleeding"],
    }
    for name, nodes in examples.items():
        kg.draw(os.path.join(FIG_DIR, name), highlight=nodes,
                title="KG neighbourhood: " + name[3:-4].replace("_", " "))
        print("saved", name)


if __name__ == "__main__":
    architecture()
    kg_views()
