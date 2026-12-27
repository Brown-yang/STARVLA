#!/usr/bin/env bash
set -euo pipefail
dir="$(cd "$(dirname "$0")" && pwd)"
cd "$dir"
mkdir -p "$dir/logs" "$dir/status"
exec 7>"$dir/.train.lock"
flock -n 7 || exit 2
exec >>"$dir/train.log" 2>&1
echo "$(date -Is) independent training queue, seed=42, steps=15000"
failed=0
run_one() {
    local kind="$1" suite="$2" variant="$3" key="${2}_${3}_s42"
    local prefix="$dir/status/$key"
    if [[ -s "$prefix.failed" ]]; then mv "$prefix.failed" "$prefix.failed.$(date +%s)"; fi
    echo "$(date -Is) training $key"
    if (
        if [[ "$kind" == main ]]; then
            cd "$dir/../endpoint-full-15k" || exit 2
            exec bash suite.sh "$suite" "$variant" train-only
        else
            cd "$dir/../e347-15k" || exit 2
            exec bash e4/run.sh "$suite" "$variant" train-only
        fi
    ) >>"$dir/logs/$key.log" 2>&1; then
        date -Is > "$prefix.tmp"
        mv "$prefix.tmp" "$prefix.ready"
        echo "$(date -Is) verified $key"
    else
        date -Is > "$prefix.failed"
        echo "$(date -Is) failure $key"
        failed=1
    fi
}
for variant in endpoint full; do
    for suite in libero_spatial libero_object; do run_one main "$suite" "$variant"; done
done
for variant in neither reward_only prox_only uniform coarse; do
    for suite in libero_goal libero_10; do run_one e4 "$suite" "$variant"; done
done
echo "$(date -Is) finished failure_flag=$failed"
exit "$failed"
