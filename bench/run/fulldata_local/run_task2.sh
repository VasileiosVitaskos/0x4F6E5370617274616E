#!/usr/bin/env bash
# Task 2 on this PC: all 128 UCR datasets, main configuration only; the few with more than 4000 series run with WORKERS_BIG (n x n matrices of up to 4.6 GB).
source "$(dirname "$0")/../common.sh"
need SPARTAN_REPO UCR_DIR
W=${WORKERS:-12}
WBIG=${WORKERS_BIG:-2}
step "task 2  clustering, main configuration, n <= 4000  ($W workers)"
$PY bench/task2_clustering.py --out res/fulldata_local/t2 --profile quick --workers "$W" --n-max 4000
step "task 2  clustering, main configuration, n > 4000  ($WBIG workers)"
$PY bench/task2_clustering.py --out res/fulldata_local/t2 --profile quick --workers "$WBIG" --n-min 4001
step "plots"
plots plots/plots_task2.py res/fulldata_local/t2/results.csv
