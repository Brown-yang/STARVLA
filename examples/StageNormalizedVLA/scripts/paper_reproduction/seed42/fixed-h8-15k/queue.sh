#!/usr/bin/env bash
set -euo pipefail
state="$(cd "$(dirname "$0")" && pwd)"
exec 9>"$state/../1b7e827-5k/.queue.lock"
flock -n 9 || exit 2
exec >>"$state/queue.log" 2>&1
echo "$(date -Is) Fixed-H=8 only, steps=15000 train_seed=42 eval_seed=7"
failed=0
for suite in libero_10 libero_goal rlbench_contact_rich libero_spatial libero_object; do
    echo "$(date -Is) start $suite"
    if bash "$state/suite.sh" "$suite" >>"$state/$suite.log" 2>&1; then
        echo "$(date -Is) complete $suite"
    else
        echo "$(date -Is) failure $suite, see $suite.log"
        failed=1
    fi
done
echo "$(date -Is) finished failure_flag=$failed"
exit "$failed"
