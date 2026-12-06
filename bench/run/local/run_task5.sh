#!/usr/bin/env bash
# Task 5 pilot on this PC: the 4 synthetic streams, every 6th real one, and the multivariate runs. Timings: few workers, so they do not
# fight over the cache; the numbers are for a first look, the cluster's are the ones for the paper.
source "$(dirname "$0")/../common.sh"
need SPARTAN_REPO TSB_DIR
W=${WORKERS:-2}
step "task 5  part uni, synthetic  ($W workers)"
$PY bench/task5_streaming.py --part uni --out res/local/t5 --workers "$W" \
  --source synthetic
step "task 5  part uni, real, shard 1/6"
$PY bench/task5_streaming.py --part uni --tsb-dir "$TSB_DIR" --out res/local/t5 --workers "$W" --source real --shard 1/6
step "task 5  part multi  (1 worker: clean timings)"
$PY bench/task5_streaming.py --part multi --out res/local/t5 --workers 1
step "plots"
plots plots/plots_task5.py res/local/t5/results.csv res/local/t5/results_1_of_6.csv
