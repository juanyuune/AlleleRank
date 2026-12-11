#!/usr/bin/env bash
# Sequential search, one stage at a time (stage 1: single windows 2,4,6,8,10; 2: window sets; 3: filters; 4: hidden size).
# Selection uses validation AUC; the test split is never scored. See the docstring of scripts/search.py for defaults.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
for stage in 1 2 3 4; do $PY scripts/search.py --stage $stage; done
