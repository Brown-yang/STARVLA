#!/usr/bin/env bash
set -euo pipefail
state="$(cd "$(dirname "$0")" && pwd)"
cd "$state"
exec 8>"$state/.lock"
flock -n 8 || exit 2
exec >>"$state/queue.log" 2>&1
echo "$(date -Is) Endpoint and Full 15000 seed 42 waiting for H8"
while tmux has-session -t '=starvla-fixed-h8-15k' 2>/dev/null; do sleep 30; done
exec 9>"$state/../1b7e827-5k/.queue.lock"
flock 9
if ! tail -1 ../fixed-h8-15k/queue.log | grep -q 'finished failure_flag='; then
    echo "$(date -Is) H8 interrupted, no automatic restart"; exit 1
fi
failed=0
for suite in libero_10 libero_goal rlbench_contact_rich libero_spatial libero_object; do
    for variant in endpoint full; do
        echo "$(date -Is) start $suite $variant"
        if bash suite.sh "$suite" "$variant" >>"$suite-$variant.log" 2>&1; then
            echo "$(date -Is) complete $suite $variant"
        else
            echo "$(date -Is) failure $suite $variant"
            failed=1
        fi
    done
done
echo "$(date -Is) finished failure_flag=$failed"
exit "$failed"
