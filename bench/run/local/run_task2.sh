#!/usr/bin/env bash
# Task 2 pilot on this PC: the same UCR datasets as task 1, main configuration.
source "$(dirname "$0")/../common.sh"
need SPARTAN_REPO UCR_DIR
W=${WORKERS:-$(nproc)}
SETS="Coffee GunPoint ECG200 CBF ItalyPowerDemand Wafer TwoPatterns"
step "task 2  clustering  ($W workers)"
$PY bench/task2_clustering.py --out res/local/t2 --profile quick --workers "$W" --datasets $SETS
step "plots"
plots plots/plots_task2.py res/local/t2/results.csv
