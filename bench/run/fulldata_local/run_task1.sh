#!/usr/bin/env bash
# Task 1 on this PC: all 128 UCR datasets, main configuration only.
source "$(dirname "$0")/../common.sh"
need SPARTAN_REPO UCR_DIR
W=${WORKERS:-12}
step "task 1  classification, all datasets, main configuration  ($W workers)"
$PY bench/task1_classification.py --out res/fulldata_local/t1 --profile quick --workers "$W"
step "plots"
plots plots/plots_task1.py res/fulldata_local/t1/results.csv
