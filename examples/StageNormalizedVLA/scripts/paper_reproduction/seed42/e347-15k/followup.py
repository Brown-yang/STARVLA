"""Summarize offline probes and complete the fixed-H8 paired table as tests land."""

import csv
import json
import subprocess
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path

import numpy as np
from paired.report import run as pair

D = Path(__file__).resolve().parent
P = D.parents[1]


def write(path, rows):
    if not rows:
        return
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)
    tmp.replace(path)


def speed():
    groups = defaultdict(list)
    for file in sorted((D / "e3/speed").glob("*.json")):
        rows = json.loads(file.read_text())
        ref = {r["t"]: r for r in rows if r["condition"] == "normal"}
        assert len(ref) == 3 and len(rows) == 12
        for r in rows:
            a = ref[r["t"]]
            assert a["target"] == r["target"] and a["copy_mse"] == r["copy_mse"]
            groups[r["suite"], r["condition"]].append(
                [
                    r["tracker"] != a["tracker"],
                    r["tracker"] == r["offline_stage"],
                    r["endpoint_mse"],
                    r["endpoint_mse"] - a["endpoint_mse"],
                ]
            )
    write(
        D / "e3/speed_summary.csv",
        [
            dict(
                suite=s,
                condition=c,
                n=len(v),
                switch_vs_normal=np.mean(v, 0)[0],
                agreement_with_offline_labels=np.mean(v, 0)[1],
                mse=np.mean(v, 0)[2],
                mse_minus_normal=np.mean(v, 0)[3],
            )
            for (s, c), v in groups.items()
        ],
    )


def ranking():
    rows = []
    for folder in [D / "e7", *sorted((D / "e7_followup").glob("*/"))]:
        files = sorted(folder.glob("drawer-*.json" if folder.name == "e7" else "probe-*.json"))
        if not files:
            continue
        trials = [json.loads(p.read_text()) for p in files]
        assert len(set(r["state"] for r in trials)) == len(trials)
        n = len(list(folder.glob("drawer-*.npz" if folder.name == "e7" else "probe-*.npz")))
        done = (folder / "ready").exists() and n == len(trials)
        for method in ["pred", "measured"]:
            records = defaultdict(list)
            for r in trials:
                scores = np.array(r[method])
                y = np.array(r["success"], dtype=bool)
                assert scores.shape == y.shape == (8,) and np.isfinite(scores).all()
                pairs = scores[y, None] - scores[None, ~y]
                pair = float(np.mean((pairs > 0) + 0.5 * (pairs == 0))) if pairs.size else None
                top = y[scores == scores.max()].mean()
                assert r[method + "_quality"]["pair_accuracy"] == pair
                records[r["demo"]].append([pair, top - y.mean(), top, y.mean()])
            item = dict(
                task=trials[0]["task"], method=method, done=done, generated=n, scored=len(trials), sources=len(records)
            )
            rng = np.random.default_rng(42)
            for i, metric in enumerate(["pair_accuracy", "top_minus_random", "top_success", "random_success"]):
                groups = [[a[i] for a in rr if a[i] is not None] for rr in records.values()]
                num = np.array(list(map(len, groups)))
                total = np.array(list(map(sum, groups)))
                if i == 0:
                    item["comparable"] = int(num.sum())
                item[metric] = float(total.sum() / num.sum()) if num.sum() else None
                if i < 2:
                    ci = [None, None]
                    if done and (num > 0).sum() > 1:
                        ids = rng.integers(len(groups), size=(2000, len(groups)))
                        k = num[ids].sum(1)
                        t = total[ids].sum(1)
                        ci = np.quantile(t[k > 0] / k[k > 0], [0.025, 0.975])
                    item[metric + "_lo"], item[metric + "_hi"] = ci
            rows.append(item)
    write(D / "e7_followup/results.csv", rows)


def e1():
    for s in ["libero_spatial", "libero_object"]:
        a = P / f"Datasets/LEROBOT_LIBERO_DATA/{s}_no_noops_1.0.0_lerobot/meta/stage_annotations.jsonl"
        out = D / f"paired/{s}-e1.ready"
        if (
            not a.exists()
            or time.time() - a.stat().st_mtime < 60
            or (out.exists() and out.stat().st_mtime >= a.stat().st_mtime)
        ):
            continue
        with (D / f"paired/{s}-e1.log").open("w") as log:
            subprocess.run(
                [
                    sys.executable,
                    str(D.parents[2] / "examples/StageNormalizedVLA/scripts/paper_reproduction/e1_stages.py"),
                    "--suite",
                    s,
                ],
                stdout=log,
                stderr=log,
                check=True,
            )
        out.write_text(time.strftime("%FT%T%z"))


def watch():
    last = None
    while True:
        active = any(
            subprocess.run(["tmux", "has-session", "-t", "=" + session], stderr=subprocess.DEVNULL).returncode == 0
            for session in [
                "starvla-fixed-h8-15k",
                "starvla-endpoint-full-15k",
                "starvla-e7-scoring",
                "starvla-e7-generate",
                "starvla-e3-speed",
            ]
        )
        for fn in [speed, ranking, e1]:
            try:
                fn()
            except Exception:
                traceback.print_exc()
        signature = [
            (str(p), p.stat().st_mtime_ns)
            for q in ("fixed-h8-15k", "endpoint-full-15k")
            for p in sorted((D.parent / q).glob("*-test.json"))
        ]
        if signature != last:
            try:
                pair()
                last = signature
                print(time.strftime("%FT%T%z"), "verified test groups", len(last), flush=True)
            except Exception:
                traceback.print_exc()
        if not active or "--watch" not in sys.argv:
            break
        time.sleep(180)


if __name__ == "__main__":
    watch()
