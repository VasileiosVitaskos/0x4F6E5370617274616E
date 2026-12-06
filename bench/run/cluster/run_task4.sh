#!/usr/bin/env bash
# Task 4, full: TLB and pruning on all 128 UCR datasets over the 28 configurations (alpha 2..16, w 4..10), and TLB over time on the
# 30 real streams (5 per family) plus the 4 synthetic ones; the drift part runs alongside, at most one process per stream.
source "$(dirname "$0")/../common.sh"
need SPARTAN_REPO UCR_DIR TSB_DIR
W=${WORKERS:-120}
D=$(( W / 4 > 34 ? 34 : (W / 4 > 0 ? W / 4 : 1) ))  # drift: at most one process per stream
step "task 4  part drift ($D workers) alongside part ucr, full  ($((W - D)) workers)"
$PY bench/task4_indexing.py --part drift --tsb-dir "$TSB_DIR" --out res/cluster/t4_drift --workers "$D" &
$PY bench/task4_indexing.py --part ucr --out res/cluster/t4_ucr --profile full --workers $((W - D)) &
wait
step "plots"
plots plots/plots_task4.py res/cluster/t4_ucr/results.csv res/cluster/t4_drift/results.csv
