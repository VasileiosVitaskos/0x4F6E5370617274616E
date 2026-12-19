#!/usr/bin/env bash
source "$(dirname "$0")/../common.sh"
need SPARTAN_REPO UCR_DIR TSB_DIR
W=${WORKERS:-120}
D=$(( W / 4 > 34 ? 34 : (W / 4 > 0 ? W / 4 : 1) ))
step "task 4  part drift ($D workers) alongside part ucr, full  ($((W - D)) workers)"
$PY bench/task4_indexing.py --part drift --tsb-dir "$TSB_DIR" --out res/cluster/t4_drift --workers "$D" &
$PY bench/task4_indexing.py --part ucr --out res/cluster/t4_ucr --profile full --workers $((W - D)) &
wait
step "plots"
plots plots/plots_task4.py res/cluster/t4_ucr/results.csv res/cluster/t4_drift/results.csv
