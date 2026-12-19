#!/usr/bin/env bash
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
