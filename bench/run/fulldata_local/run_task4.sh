#!/usr/bin/env bash
# Task 4 on this PC: TLB and pruning on all 128 UCR datasets (main configuration) alongside TLB over time on every long stream.
source "$(dirname "$0")/../common.sh"
need SPARTAN_REPO UCR_DIR TSB_DIR
W=${WORKERS:-12}
D=$(( W / 4 > 0 ? W / 4 : 1 ))  # drift: a quarter of the processes
step "task 4  part drift ($D workers) alongside part ucr, main configuration  ($((W - D)) workers)"
$PY bench/task4_indexing.py --part drift --tsb-dir "$TSB_DIR" --out res/fulldata_local/t4_drift --workers "$D" &
$PY bench/task4_indexing.py --part ucr --out res/fulldata_local/t4_ucr --profile quick --workers $((W - D)) &
wait
step "plots"
plots plots/plots_task4.py res/fulldata_local/t4_ucr/results.csv res/fulldata_local/t4_drift/results.csv
