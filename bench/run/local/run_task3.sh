#!/usr/bin/env bash
# Task 3 pilot on this PC: every 40th TSB-UAD series and every 20th TSB-AD-U one at stride 25, the two flat NASA series on their own,
# every 10th TSB-AD-M series for 3b. A shard is a fixed spread over all collections, the same on every run.
source "$(dirname "$0")/../common.sh"
need SPARTAN_REPO TSB_DIR
W=${WORKERS:-$(nproc)}
step "task 3a  TSB-UAD, stride 25, shard 1/40  ($W workers)"
$PY bench/task3a_anomaly.py --archive tsb-uad --tsb-dir "$TSB_DIR" --stride 25 --out res/local/t3a_uad_s25 --workers "$W" --shard 1/40
step "task 3a  the flat NASA series"
$PY bench/task3a_anomaly.py --archive tsb-uad --tsb-dir "$TSB_DIR" --stride 25 --out res/local/t3a_flat --workers "$W" \
  --datasets NASA-SMAP/A-1.test.out NASA-MSL/D-14.test.out
RESULTS="res/local/t3a_uad_s25/results_1_of_40.csv res/local/t3a_flat/results.csv"
if [[ ${PROFILE:-quick} == full ]]; then  # the stride-1 code path of the cluster, on the two short series
  step "task 3a  the flat NASA series at stride 1"
  $PY bench/task3a_anomaly.py --archive tsb-uad --tsb-dir "$TSB_DIR" --stride 1 --out res/local/t3a_uad_s1 --workers "$W" \
    --datasets NASA-SMAP/A-1.test.out NASA-MSL/D-14.test.out
  RESULTS="$RESULTS res/local/t3a_uad_s1/results.csv"
fi
if [[ -n "${TSB_AD_U:-}" ]]; then
  need TSB_AD_U
  step "task 3a  TSB-AD-U, stride 25, shard 1/20"
  $PY bench/task3a_anomaly.py --archive tsb-ad-u --tsb-dir "$TSB_AD_U" --stride 25 --out res/local/t3a_adu_s25 --workers "$W" --shard 1/20
  RESULTS="$RESULTS res/local/t3a_adu_s25/results_1_of_20.csv"
fi
if [[ -n "${TSB_AD_M:-}" ]]; then
  need TSB_AD_M
  step "task 3b  TSB-AD-M, stride 10, shard 1/10"
  $PY bench/task3b_multivariate.py --tsb-dir "$TSB_AD_M" --out res/local/t3b --workers "$W" --shard 1/10
  RESULTS="$RESULTS res/local/t3b/results_1_of_10.csv"
fi
step "plots"
plots plots/plots_task3.py $RESULTS -- ${TSB_AD_M:+--tsb-dir "$TSB_AD_M"}
