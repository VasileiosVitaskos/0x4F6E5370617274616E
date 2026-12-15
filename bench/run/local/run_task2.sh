#!/usr/bin/env bash
source "$(dirname "$0")/../common.sh"
need SPARTAN_REPO UCR_DIR
W=${WORKERS:-$(nproc)}
PROFILE=${PROFILE:-quick}
SETS="Coffee GunPoint ECG200 CBF ItalyPowerDemand Wafer TwoPatterns"
[[ $PROFILE == full ]] && SETS="Coffee GunPoint ECG200 ItalyPowerDemand Wafer"
step "task 2  clustering  ($W workers)"
$PY bench/task2_clustering.py --out res/local/t2 --profile "$PROFILE" --workers "$W" --datasets $SETS
step "plots"
plots plots/plots_task2.py res/local/t2/results.csv
