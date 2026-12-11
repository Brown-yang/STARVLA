#!/usr/bin/env bash
# Robust mirror download for the ten official LIBERO-Goal HDF5 files.
# huggingface_hub 0.35 rejects mirror LFS responses that omit Content-Length;
# curl can safely resume them, and exact Hub API sizes provide fail-closed checks.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$PROJECT_ROOT"

ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
REPO="datasets/yifengzhu-hf/LIBERO-datasets"
DEST="${DEST:-playground/Datasets/LIBERO_OFFICIAL/libero_goal}"
REPORT="${REPORT:-paper/results/runtime_gates/official_libero_goal_hdf5.json}"
mkdir -p "$DEST"

files=(
  open_the_middle_drawer_of_the_cabinet_demo.hdf5
  open_the_top_drawer_and_put_the_bowl_inside_demo.hdf5
  push_the_plate_to_the_front_of_the_stove_demo.hdf5
  put_the_bowl_on_the_plate_demo.hdf5
  put_the_bowl_on_the_stove_demo.hdf5
  put_the_bowl_on_top_of_the_cabinet_demo.hdf5
  put_the_cream_cheese_in_the_bowl_demo.hdf5
  put_the_wine_bottle_on_the_rack_demo.hdf5
  put_the_wine_bottle_on_top_of_the_cabinet_demo.hdf5
  turn_on_the_stove_demo.hdf5
)
sizes=(
  702223367
  1017886342
  762855139
  468246288
  509123820
  510414285
  535715512
  878958730
  540179470
  447509922
)
hashes=(
  20252c7cf98cd7437061f7f200ae7b6cb6219fabbd53b4536dfaa8abda6ab737
  1b50d99a053a7e4547c9ae9ccd2e3cd762543d27be78f240f13440d7ae487ae8
  36b4e1bced49d2f4ff6b2fce6b1596a63978e14199e2513cd0df71e127bf47a6
  e69528b0cf10dfc59b20698e12ec2affc03f3887309034d3eb74cac3ec929406
  ff77d3bf0f89a147d423840ecbd842cd63c3c55aeead91f88dbc0917be473e99
  e14c84ebc820a13ef9a92ca82a7f04bb299f0ee96dfe9cc907bab71aeb2683b2
  ee58a7d72c143a71bf1448674e70940ac7781c1d1bb10a1b0c7a5c69b26abbef
  f9092aa70734fc4083e97fc58c3ba25f87c614d18326182ddc7a455f0ab4da2e
  7dc087a7596d5cbbe394f681b21a0be434438b0dca73ac430c293fe4c818404a
  387fc10747696b80dea6ed8d7f2beaa162bf92ae11750b241073cbd33aac73d5
)

for index in "${!files[@]}"; do
  name="${files[$index]}"
  expected="${sizes[$index]}"
  expected_hash="${hashes[$index]}"
  target="$DEST/$name"
  part="$target.part"
  if [[ -f "$target" && "$(stat -c %s "$target")" == "$expected" ]]; then
    actual_hash="$(sha256sum "$target" | awk '{print $1}')"
    if [[ "$actual_hash" == "$expected_hash" ]]; then
      echo "[$(date -Is)] verified existing $name ($expected bytes, sha256=$actual_hash)"
      continue
    fi
  fi
  if [[ -f "$target" ]]; then
    echo "[$(date -Is)] invalid completed size for $target; moving it aside" >&2
    mv "$target" "$target.invalid.$(date +%s)"
  fi
  echo "[$(date -Is)] downloading $name ($expected bytes)"
  curl --fail --location --retry 30 --retry-all-errors --retry-delay 5 \
    --connect-timeout 60 --max-time 0 --continue-at - \
    --output "$part" \
    "$ENDPOINT/$REPO/resolve/main/libero_goal/$name"
  actual="$(stat -c %s "$part")"
  if [[ "$actual" != "$expected" ]]; then
    echo "[ERROR] $name size mismatch: expected=$expected actual=$actual" >&2
    mv "$part" "$part.invalid-size.$(date +%s)"
    exit 1
  fi
  actual_hash="$(sha256sum "$part" | awk '{print $1}')"
  if [[ "$actual_hash" != "$expected_hash" ]]; then
    echo "[ERROR] $name SHA-256 mismatch: expected=$expected_hash actual=$actual_hash" >&2
    mv "$part" "$part.invalid-sha256.$(date +%s)"
    exit 1
  fi
  mv "$part" "$target"
  echo "[$(date -Is)] verified $name"
done

echo "[$(date -Is)] all 10 official LIBERO-Goal files verified"

/home/wy2025030152/.conda/envs/starVLA/bin/python - "$DEST" "$REPORT" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

import h5py

root = Path(sys.argv[1])
output = Path(sys.argv[2])
rows = []
def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

for path in sorted(root.glob("*.hdf5")):
    with h5py.File(path, "r") as handle:
        if "data" not in handle:
            raise SystemExit(f"missing /data group in {path}")
        demonstrations = len(handle["data"].keys())
    rows.append({
        "file": str(path),
        "bytes": path.stat().st_size,
        "sha256": sha256(path),
        "demonstrations": demonstrations,
    })
if len(rows) != 10:
    raise SystemExit(f"expected 10 task files, found {len(rows)}")
if any(row["demonstrations"] != 50 for row in rows):
    raise SystemExit(f"expected 50 demonstrations per task, found {rows}")
payload = {
    "status": "passed",
    "source": "yifengzhu-hf/LIBERO-datasets/libero_goal",
    "files": rows,
    "total_files": len(rows),
    "total_demonstrations": sum(row["demonstrations"] for row in rows),
    "total_bytes": sum(row["bytes"] for row in rows),
    "usage": "coverage audit and fallback; formal project training uses the documented no_noops LeRobot dataset",
}
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(payload, indent=2) + "\n")
print(json.dumps(payload, indent=2))
PY
