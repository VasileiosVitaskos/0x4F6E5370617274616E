#!/usr/bin/env bash
# Task 5: timings, so this one runs alone only after 1-4 are finished and with a few processes: 8 for the 34 long streams, 1 for the multivariate runs.
# Every timing is single-threaded C, ours and the rebuilt batch alike common.py pins the BLAS and numba threads to 1.
source "$(dirname "$0")/../common.sh"
need SPARTAN_REPO TSB_DIR
W=${WORKERS:-8}
step "task 5  part uni  ($W workers)"
$PY bench/task5_streaming.py --part uni --tsb-dir "$TSB_DIR" --out res/cluster/t5 --workers "$W"
step "task 5  part multi  (1 worker)"
$PY bench/task5_streaming.py --part multi --out res/cluster/t5 --workers 1
step "plots"
plots plots/plots_task5.py res/cluster/t5/results.csv
