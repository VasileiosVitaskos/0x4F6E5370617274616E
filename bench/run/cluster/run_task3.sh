#!/usr/bin/env bash
# Task 3, full: 3a on TSB-UAD at strides 25 and 1 and on TSB-AD-U at stride 25, 3b on TSB-AD-M. The two stride-25 runs and 3b share
# the machine at once; stride 1 runs last on its own, with fewer processes (a series of 10^6 points is 10^6 windows of 100).
source "$(dirname "$0")/../common.sh"
need SPARTAN_REPO TSB_DIR TSB_AD_U TSB_AD_M
W=${WORKERS:-120}
step "task 3a TSB-UAD s25, 3a TSB-AD-U s25 and 3b at the same time  ($((W / 3)) workers each)"
$PY bench/task3a_anomaly.py --archive tsb-uad --tsb-dir "$TSB_DIR" --stride 25 --out res/cluster/t3a_uad_s25 --workers $((W / 3)) &
$PY bench/task3a_anomaly.py --archive tsb-ad-u --tsb-dir "$TSB_AD_U" --stride 25 --out res/cluster/t3a_adu_s25 --workers $((W / 3)) &
$PY bench/task3b_multivariate.py --tsb-dir "$TSB_AD_M" --out res/cluster/t3b --workers $((W / 3)) &
wait
WS1=${WORKERS_S1:-48}
step "task 3a TSB-UAD s1  ($WS1 workers)"
$PY bench/task3a_anomaly.py --archive tsb-uad --tsb-dir "$TSB_DIR" --stride 1 --out res/cluster/t3a_uad_s1 --workers "$WS1"
step "plots"
plots plots/plots_task3.py res/cluster/t3a_uad_s25/results.csv res/cluster/t3a_uad_s1/results.csv res/cluster/t3a_adu_s25/results.csv \
  res/cluster/t3b/results.csv -- --tsb-dir "$TSB_AD_M"
