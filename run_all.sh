#!/usr/bin/env bash
# Reproduce every dataset, result table and figure from scratch.
#   bash run_all.sh
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python}
"$PY" setup_resources.py
"$PY" data/build_task_a_datasets.py
"$PY" data/build_task_b_dataset.py
"$PY" kg/build_kg.py
cd evaluation
"$PY" tune_weights.py            # Task A parameter search on the dev set (~5 min)
"$PY" evaluate_task_a.py         # Task A: baseline vs intelligent
"$PY" evaluate_task_b.py --tune  # Task B: kappa/nu search on the KG dev set
"$PY" evaluate_task_b.py         # Task B: Task A as-is vs Strategy 1 vs Strategy 2
"$PY" evaluate_task_b.py --dataset independent_task_b.json --tag task_b_independent  # Task B: holdout
"$PY" perturbation.py            # Task B: KG perturbation experiment
"$PY" make_figures.py            # architecture diagram + KG figures
echo "All results written to results/ and report/figures/"
