#!/usr/bin/env bash
# Task 3 on this PC: all of TSB-UAD and TSB-AD-U at stride 25 and all of TSB-AD-M, side by side with a third of the processes each; no stride 1.
source "$(dirname "$0")/../common.sh"
need SPARTAN_REPO TSB_DIR TSB_AD_U TSB_AD_M
W=${WORKERS:-12}
step "task 3a TSB-UAD s25, 3a TSB-AD-U s25 and 3b at the same time  ($((W / 3)) workers each)"
$PY bench/task3a_anomaly.py --archive tsb-uad --tsb-dir "$TSB_DIR" --stride 25 --out res/fulldata_local/t3a_uad_s25 --workers $((W / 3)) &
$PY bench/task3a_anomaly.py --archive tsb-ad-u --tsb-dir "$TSB_AD_U" --stride 25 --out res/fulldata_local/t3a_adu_s25 --workers $((W / 3)) &
$PY bench/task3b_multivariate.py --tsb-dir "$TSB_AD_M" --out res/fulldata_local/t3b --workers $((W / 3)) &
wait
step "plots"
plots plots/plots_task3.py res/fulldata_local/t3a_uad_s25/results.csv res/fulldata_local/t3a_adu_s25/results.csv \
  res/fulldata_local/t3b/results.csv -- --tsb-dir "$TSB_AD_M"
