#!/usr/bin/env bash
set -euo pipefail
dir="$(cd "$(dirname "$0")" && pwd)"
name="$1"
echo "$(date -Is) waiting for verified final weights: $name"
while [[ ! -s "$dir/status/$name.ready" ]]; do
    if [[ -s "$dir/status/$name.failed" ]]; then
        echo "Training failed: see $dir/logs/$name.log"; exit 1
    fi
    sleep 15
done
echo "$(date -Is) verified weights ready: $name"
