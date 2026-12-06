#!/usr/bin/env bash
# Task 1 pilot on this PC: a few UCR datasets, main configuration. Two of them have more than 512 train series, so the online part runs.
source "$(dirname "$0")/../common.sh"
need SPARTAN_REPO UCR_DIR
W=${WORKERS:-$(nproc)}
SETS="Coffee GunPoint ECG200 CBF ItalyPowerDemand Wafer TwoPatterns"
step "task 1  classification  ($W workers)"
$PY bench/task1_classification.py --out res/local/t1 --profile quick --workers "$W" --datasets $SETS
step "plots"
plots plots/plots_task1.py res/local/t1/results.csv
