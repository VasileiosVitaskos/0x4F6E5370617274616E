#!/usr/bin/env bash
# Tasks 1 to 4 side by side, each with a quarter of the processes, then task 5 alone (it measures time). Each task writes its own
# folder and log, so nothing is shared; the terminal shows one line per task when it ends. TOTAL sets the processes (default $(nproc)).
source "$(dirname "$0")/../common.sh"
TOTAL=${TOTAL:-$(nproc)}
EACH=$(( TOTAL / 4 > 0 ? TOTAL / 4 : 1 ))
LOGS=res/local/logs
mkdir -p "$LOGS"
for t in 1 2 3 4; do
  WORKERS=$EACH bash bench/run/local/run_task$t.sh > "$LOGS/t$t.log" 2>&1 &
  echo "task $t started  ($EACH workers, log $LOGS/t$t.log)"
done
fail=0
for t in 1 2 3 4; do wait -n || fail=1; done
step "tasks 1-4 finished"
for t in 1 2 3 4; do echo "task $t: $(tr '\r' '\n' < "$LOGS/t$t.log" | grep -E '^(done|wrote|set |onlinespartan|another|.* holds results)' | tr '\n' ' ')"; done
step "task 5 alone"
bash bench/run/local/run_task5.sh > "$LOGS/t5.log" 2>&1 || fail=1
echo "task 5: $(tr '\r' '\n' < "$LOGS/t5.log" | grep -E '^(done|wrote|set |onlinespartan|another|.* holds results)' | tr '\n' ' ')"
exit $fail
