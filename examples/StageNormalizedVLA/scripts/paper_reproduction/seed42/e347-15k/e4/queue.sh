#!/usr/bin/env bash
set -euo pipefail
source env.sh
exec >>e4/queue.log 2>&1
exec 8>e4/.lock
flock -n 8 || exit 1
test -s e4/ready
"$py" e4/check.py
echo "$(date -Is) E4 prepared. Waiting for H8, Endpoint and Full."
while tmux has-session -t '=starvla-endpoint-full-15k' 2>/dev/null || tmux has-session -t '=starvla-fixed-h8-15k' 2>/dev/null; do sleep 60; done
exec 9>../1b7e827-5k/.queue.lock
flock 9
for q in ../fixed-h8-15k ../endpoint-full-15k; do
 if ! tail -1 "$q/queue.log" | grep -q 'finished failure_flag='; then echo "Previous queue interrupted. Pausing."; exit 1; fi
done
failed=0
for a in neither reward_only prox_only uniform coarse; do
 for s in libero_goal libero_10; do
  echo "$(date -Is) start $s $a"
  if bash e4/run.sh "$s" "$a" >>"e4/$s-$a.log" 2>&1; then echo "$(date -Is) complete $s $a"
  else failed=1; echo "$(date -Is) failure $s $a"; fi
 done
done
echo "$(date -Is) finished failure_flag=$failed"
exit "$failed"
