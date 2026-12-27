"""Score independent inclusive-frame segment annotations. No model-derived ground truth."""

import collections
import csv
import json
import statistics
import sys
from pathlib import Path

D = Path(__file__).resolve().parent


def changes(labels):
    return [(i, labels[i - 1], labels[i]) for i in range(1, len(labels)) if labels[i] != labels[i - 1]]


def match(actual, pred, tolerance=8):
    # Ordered transition match, maximize matches and then minimize total temporal error.
    a, b = changes(actual), changes(pred)
    dp = [[() for _ in range(len(b) + 1)] for _ in range(len(a) + 1)]
    for i, (x, s, t) in enumerate(a, 1):
        for j, (y, u, v) in enumerate(b, 1):
            options = [dp[i - 1][j], dp[i][j - 1]]
            if s == u and t == v and abs(x - y) <= tolerance:
                options.append(dp[i - 1][j - 1] + (abs(x - y),))
            dp[i][j] = max(options, key=lambda z: (len(z), -sum(z)))
    return len(a), len(b), dp[-1][-1]


def score(rows):
    matrix = [[0] * 6 for _ in range(6)]
    g = p = 0
    errors = []
    for true, pred in rows:
        if len(true) != len(pred) or not true:
            raise ValueError("Incomplete coverage")
        for a, b in zip(true, pred):
            if not 0 <= a < 6 or not 0 <= b < 6:
                raise ValueError("Invalid class")
            matrix[a][b] += 1
        x, y, e = match(true, pred)
        g += x
        p += y
        errors.extend(e)
    f1 = []
    for s in range(6):
        d = sum(matrix[s]) + sum(row[s] for row in matrix)
        f1.append(2 * matrix[s][s] / d if d else None)
    return dict(
        clips=len(rows),
        confusion=matrix,
        class_f1=f1,
        macro_f1_present=statistics.mean(v for v in f1 if v is not None),
        true_boundaries=g,
        predicted_boundaries=p,
        matched=len(errors),
        tolerance_frames=8,
        boundary_mae_frames=statistics.mean(errors) if errors else None,
        miss_rate=1 - len(errors) / g if g else None,
    )


def main(file):
    key = {r["clip"]: r for r in csv.DictReader((D / "sample_key.csv").open())}
    labels = collections.defaultdict(list)
    oracles = set()
    for r in csv.DictReader(open(file)):
        c = r["clip"]
        annotator = r["annotator"].strip()
        if not annotator or c not in key:
            raise ValueError(c)
        oracles.add(annotator)
        start, end = int(r["start_frame"]), int(r["end_frame"])
        if start != len(labels[c]) or end < start or end >= int(key[c]["steps"]):
            raise ValueError((c, start, end))
        labels[c].extend([int(r["stage_id"])] * (end - start + 1))
    if not labels:
        raise ValueError("No independent labels")
    groups = collections.defaultdict(list)
    for suite in ("libero_goal", "libero_10"):
        path = D.parents[2] / "evaluations/paper-15k-1b7e827" / f"{suite}_endpoint_s42/test/episode_results.jsonl"
        data = {r["initial_state_sha256"]: r for r in map(json.loads, path.open())}
        for c, true in labels.items():
            if key[c]["suite"] != suite:
                continue
            r = data[key[c]["reset"]]
            pred = [x["predicted_stage_id"] for x in r["stage_predictions"] for _ in range(8)][: r["steps"]]
            groups[suite].append((true, pred))
    print(
        json.dumps(
            dict(
                annotators=sorted(oracles),
                complete=len(labels) == len(key),
                groups={k: score(v) for k, v in groups.items()},
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main(sys.argv[1])
