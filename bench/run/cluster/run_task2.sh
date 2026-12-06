#!/usr/bin/env bash
# Task 2, full sweep, in two passes by size: the n x n matrix of a dataset with n series is 8 n^2 bytes per process
# (n = 4000: 128 MB; n = 24000: 4.6 GB), so the large ones run with few processes.
source "$(dirname "$0")/../common.sh"
need SPARTAN_REPO UCR_DIR
W=${WORKERS:-120}
WBIG=${WORKERS_BIG:-12}
step "task 2  clustering, full, n <= 4000  ($W workers)"
$PY bench/task2_clustering.py --out res/cluster/t2 --profile full --workers "$W" --n-max 4000
step "task 2  clustering, full, n > 4000  ($WBIG workers)"
$PY bench/task2_clustering.py --out res/cluster/t2 --profile full --workers "$WBIG" --n-min 4001
step "plots"
plots plots/plots_task2.py res/cluster/t2/results.csv
