#!/usr/bin/env bash
source "$(dirname "$0")/../common.sh"
need SPARTAN_REPO UCR_DIR
W=${WORKERS:-$(nproc)}
PROFILE=${PROFILE:-quick}
SETS="Coffee GunPoint ECG200 CBF ItalyPowerDemand Wafer TwoPatterns"
[[ $PROFILE == full ]] && SETS="Coffee GunPoint ECG200 ItalyPowerDemand Wafer"
step "task 1  classification  ($W workers)"
$PY bench/task1_classification.py --out res/local/t1 --profile "$PROFILE" --workers "$W" --datasets $SETS
step "plots"
plots plots/plots_task1.py res/local/t1/results.csv
