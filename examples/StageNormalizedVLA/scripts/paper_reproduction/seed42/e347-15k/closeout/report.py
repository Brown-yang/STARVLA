"""Report only verified seed-42 tests. No training or simulation is launched."""

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
R = D.parents[1]
E = D.parent / "e4"


def write(name, rows):
    tmp = D / (name + ".tmp")
    with tmp.open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    tmp.replace(D / name)


def load(meta, s, v):
    a = json.loads(meta.read_text())
    path = Path(a["output"])
    rl = s == "rlbench_contact_rich"
    data = (
        [json.loads(f.read_text()) for f in sorted(path.glob("*_????.json"))]
        if rl
        else list(map(json.loads, (path / "episode_results.jsonl").open()))
    )
    name = f"{s}_{v}_s42"
    keys = {(r["task"], r["episode_index"]): r for r in data}
    expected = 40 if rl else 400
    assert len(keys) == len(data) == expected and sum(r["success"] for r in data) == a.get(
        "successes", a.get("success")
    ), meta
    assert all(
        r["seed"] == 7 and Path(r["checkpoint"]).parents[1].name == name and r["initial_state_sha256"] for r in data
    ), name
    return keys


def build():
    main = []
    abl = []
    paired = []
    for s in ("libero_10", "libero_goal", "libero_spatial", "libero_object", "rlbench_contact_rich"):
        cache = {}
        for v in ("fixed_h8", "endpoint", "full", "neither", "reward_only", "prox_only", "uniform", "coarse"):
            if v == "fixed_h8":
                f = R / "fixed-h8-15k" / f"{s}-test.json"
            elif v in ("endpoint", "full"):
                f = R / "endpoint-full-15k" / f"{s}-{v}-test.json"
            elif s not in ("libero_10", "libero_goal"):
                continue
            else:
                f = E / f"{s}-{v}.result.json"
            is_main = v in ("fixed_h8", "endpoint", "full")
            if not f.exists() and not is_main:
                abl.append(dict(suite=s, variant=v, status="pending", n="", successes="", success_pct=""))
                continue
            rows = load(f, s, v)
            if cache:
                ref = cache["fixed_h8"]
                assert rows.keys() == ref.keys() and all(
                    rows[k]["initial_state_sha256"] == ref[k]["initial_state_sha256"] for k in rows
                ), f
            cache[v] = rows
            wins = sum(x["success"] for x in rows.values())
            result = dict(
                suite=s,
                variant=v,
                status="verified",
                n=len(rows),
                successes=wins,
                success_pct=round(100 * wins / len(rows), 3),
            )
            (main if is_main else abl).append(result)
            if is_main or v not in ("neither", "reward_only", "prox_only", "uniform", "coarse"):
                continue
            baseline = "endpoint" if v in ("uniform", "coarse") else "full"
            b = cache[baseline]
            rng = np.random.default_rng(42)
            diffs = np.array([int(rows[k]["success"]) - int(b[k]["success"]) for k in sorted(b)]).reshape(10, 40)
            sims = np.mean([rng.choice(row, size=(10000, 40)).mean(axis=1) for row in diffs], axis=0) * 100
            lo, hi = np.percentile(sims, [2.5, 97.5])
            paired.append(
                dict(
                    suite=s,
                    reference=baseline,
                    variant=v,
                    pairs=diffs.size,
                    variant_only=int((diffs > 0).sum()),
                    reference_only=int((diffs < 0).sum()),
                    delta_pp=round(diffs.mean() * 100, 3),
                    lo95_pp=round(lo, 3),
                    hi95_pp=round(hi, 3),
                )
            )
    assert len(main) == 15 and len(abl) == 10
    write("main.csv", main)
    write("e4.csv", abl)
    if paired:
        write("e4_paired.csv", paired)
    print(time.strftime("%FT%T%z"), len(main), "main", len(paired), "E4 verified", flush=True)
    return len(paired)


if __name__ == "__main__":
    previous = None
    while True:
        signature = sorted((p.name, p.stat().st_mtime_ns) for p in E.glob("*.result.json"))
        if signature != previous:
            if build() == 10:
                break
            previous = signature
        if "--watch" not in sys.argv or "finished failure_flag=" in (E / "queue.log").read_text().splitlines()[-1]:
            break
        time.sleep(120)
