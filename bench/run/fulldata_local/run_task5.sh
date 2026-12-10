#!/usr/bin/env bash
# Task 5 on this PC: every long stream and the multivariate runs; it measures time, so it runs alone with few processes.
source "$(dirname "$0")/../common.sh"
need SPARTAN_REPO TSB_DIR
W=${WORKERS:-4}
step "task 5  part uni  ($W workers)"
$PY bench/task5_streaming.py --part uni --tsb-dir "$TSB_DIR" --out res/fulldata_local/t5 --workers "$W"
step "task 5  part multi  (1 worker)"
$PY bench/task5_streaming.py --part multi --out res/fulldata_local/t5 --workers 1
step "plots"
plots plots/plots_task5.py res/fulldata_local/t5/results.csv
