#!/usr/bin/env bash
# Task 4 pilot on this PC: TLB and pruning on the task 1 datasets, main configuration (PROFILE=full: every configuration); TLB over time on the 4 synthetic streams and every 6th real one.
source "$(dirname "$0")/../common.sh"
need SPARTAN_REPO UCR_DIR TSB_DIR
W=${WORKERS:-$(nproc)}
PROFILE=${PROFILE:-quick}
SETS="Coffee GunPoint ECG200 CBF ItalyPowerDemand Wafer TwoPatterns"
[[ $PROFILE == full ]] && SETS="Coffee GunPoint ECG200 ItalyPowerDemand Wafer"  # every configuration: smaller sets, Wafer keeps the online part
step "task 4  part ucr  ($W workers)"
$PY bench/task4_indexing.py --part ucr --out res/local/t4_ucr --profile "$PROFILE" --workers "$W" --datasets $SETS
step "task 4  part drift, synthetic"
$PY bench/task4_indexing.py --part drift --out res/local/t4_drift --workers "$W" \
  --source synthetic
step "task 4  part drift, real, shard 1/6"
$PY bench/task4_indexing.py --part drift --tsb-dir "$TSB_DIR" --out res/local/t4_drift --workers "$W" --source real --shard 1/6
step "plots"
plots plots/plots_task4.py res/local/t4_ucr/results.csv res/local/t4_drift/results.csv res/local/t4_drift/results_1_of_6.csv
