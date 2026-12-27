"""Single-seed matched formal tests, not mixed with H* results."""

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from examples.StageNormalizedVLA.experiments.compare_rollouts import load_episodes, paired_rows

D = Path(__file__).resolve().parent
base = D.parents[1]


def save(name, rows):
    if not rows:
        return
    p = D / name
    tmp = p.with_suffix(".tmp")
    with tmp.open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(p)


def data(s, v):
    meta = base / (
        "fixed-h8-15k/" + s + "-test.json" if v == "fixed_h8" else "endpoint-full-15k/" + s + "-" + v + "-test.json"
    )
    if not meta.exists():
        return None
    m = json.loads(meta.read_text())
    assert (m["steps"], m["train_seed"], m["eval_seed"], m["suite"], m["split"]) == (15000, 42, 7, s, "test")
    assert Path(m["checkpoint"]).parents[1].name == f"{s}_{v}_s42"
    records = load_episodes(Path(m["output"]))
    rl = s == "rlbench_contact_rich"
    assert len(records) == (40 if rl else 400)
    assert all(k[3] == 7 and r["checkpoint"] == m["checkpoint"] for k, r in records.items())
    for task in set(k[2] for k in records):
        assert {k[-1] for k in records if k[2] == task} == set(range(10, 30 if rl else 50))
    return records


def run():
    report = []
    tasks = []
    detail = []
    outcomes = []
    for s in ["libero_goal", "libero_10", "rlbench_contact_rich", "libero_spatial", "libero_object"]:
        runs = {v: r for v in ["fixed_h8", "endpoint", "full"] if (r := data(s, v))}
        for v, r in runs.items():
            for t in sorted({k[2] for k in r}):
                rr = [row for k, row in r.items() if k[2] == t]
                outcomes.append(
                    dict(
                        suite=s,
                        model=v,
                        task=t,
                        n=len(rr),
                        successes=sum(x["success"] for x in rr),
                        mean_steps=round(np.mean([x["steps"] for x in rr]), 2),
                        end_reasons=json.dumps(
                            dict(Counter(x["stop_reason"] for x in rr if "stop_reason" in x)), sort_keys=True
                        ),
                    )
                )
        for a, b in [("fixed_h8", "endpoint"), ("fixed_h8", "full"), ("endpoint", "full")]:
            if a not in runs or b not in runs:
                continue
            left, right = runs[a], runs[b]
            groups = list(paired_rows(left, right))
            deltas = []
            for row in groups:
                tasks.append(
                    dict(
                        suite=s,
                        baseline=a,
                        comparison=b,
                        task=row["task"],
                        n=row["pairs"],
                        base_success=row["fixed_successes"],
                        compare_success=row["endpoint_successes"],
                        base_only=row["fixed_only"],
                        compare_only=row["endpoint_only"],
                        difference_pp=row["delta_pp"],
                    )
                )
                d = []
                for k in sorted(left):
                    if k[2] != row["task"]:
                        continue
                    x, y = left[k], right[k]
                    d.append(int(y["success"]) - int(x["success"]))
                    detail.append(
                        dict(
                            suite=s,
                            baseline=a,
                            comparison=b,
                            task=k[2],
                            reset=k[-1],
                            fingerprint=x["initial_state_sha256"],
                            base_success=int(x["success"]),
                            compare_success=int(y["success"]),
                            base_video=x["video"],
                            compare_video=y["video"],
                        )
                    )
                deltas.append(d)
            rng = np.random.default_rng(20261223)
            sim = np.mean([rng.choice(d, size=(20000, len(d))).mean(axis=1) for d in deltas], axis=0) * 100
            low, high = np.percentile(sim, [2.5, 97.5])
            diff = np.array(deltas)
            report.append(
                dict(
                    suite=s,
                    baseline=a,
                    comparison=b,
                    pairs=diff.size,
                    base_success=sum(x["success"] for x in left.values()),
                    compare_success=sum(x["success"] for x in right.values()),
                    base_only=int((diff < 0).sum()),
                    compare_only=int((diff > 0).sum()),
                    delta_pp=round(diff.mean() * 100, 3),
                    lower95_pp=round(low, 3),
                    upper95_pp=round(high, 3),
                )
            )
    for filename, rows in [
        ("outcomes.csv", outcomes),
        ("comparisons.csv", report),
        ("tasks.csv", tasks),
        ("pairs.csv", detail),
    ]:
        save(filename, rows)


if __name__ == "__main__":
    run()
