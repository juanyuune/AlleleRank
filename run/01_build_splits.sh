#!/usr/bin/env bash
# Needs data/el_train.csv (see data/README_data.md). Writes derived/el_train_dedup_split.csv and results/splits_report.txt.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
mkdir -p results derived
$PY scripts/build_splits.py
