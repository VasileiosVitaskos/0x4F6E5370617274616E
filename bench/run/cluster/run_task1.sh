#!/usr/bin/env bash
# Task 1, full sweep: all 128 UCR datasets, profile full. One process per core; lower WORKERS if memory runs short
# (the largest datasets hold test x train distance matrices of a few hundred MB per process).
source "$(dirname "$0")/../common.sh"
need SPARTAN_REPO UCR_DIR
W=${WORKERS:-120}
step "task 1  classification, full  ($W workers)"
$PY bench/task1_classification.py --out res/cluster/t1 --profile full --workers "$W"
step "plots"
plots plots/plots_task1.py res/cluster/t1/results.csv
