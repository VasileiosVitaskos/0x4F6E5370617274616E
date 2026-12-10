#!/usr/bin/env bash
# All tasks on this PC, one at a time with every process (task 3 is most of the time), task 5 last; logs in res/fulldata_local/logs.
source "$(dirname "$0")/../common.sh"
TOTAL=${TOTAL:-12}
LOGS=res/fulldata_local/logs
mkdir -p "$LOGS"
fail=0
for t in 1 2 4 3 5; do
  w=$TOTAL; [[ $t == 5 ]] && w=4
  echo "task $t started  ($w workers, log $LOGS/t$t.log)"
  WORKERS=$w bash bench/run/fulldata_local/run_task$t.sh > "$LOGS/t$t.log" 2>&1 || fail=1
  echo "task $t: $(tr '\r' '\n' < "$LOGS/t$t.log" | grep -E '^(done|wrote|set |onlinespartan|another|.* holds results)' | tr '\n' ' ')"
done
exit $fail
