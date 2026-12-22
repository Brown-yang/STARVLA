"""Build a video inventory and matched test records for the frozen 15k cohort."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from examples.StageNormalizedVLA.experiments.compare_rollouts import load_episodes, paired_rows


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def export(root, out):
    out.mkdir(parents=True, exist_ok=True)
    inventory, matched, failed = [], [], []
    videos = {}
    # Inventory only the original, flat run layout. Later v2 re-evaluations are separate.
    for file in sorted(root.glob("*/*/*.mp4")):
        if file.name.endswith(".partial.mp4") or not file.stat().st_size:
            continue
        rel = file.relative_to(root).as_posix()
        split = file.parent.name
        suite = file.parent.parent.name
        status = "unpaired_v1" if suite.startswith("rlbench_") else split
        videos[rel] = len(inventory) + 1
        inventory.append(dict(id=videos[rel], path=rel, bytes=file.stat().st_size,
                              sha256=digest(file), status=status))
    for suite in ("libero_10", "libero_goal", "rlbench_contact_rich"):
        for seed in (42, 43):
            if suite == "rlbench_contact_rich":
                h = 4
            else:
                info = json.loads((root / "e2-paired" / f"{suite}-42-43.json").read_text())
                h = info["validation"][str(seed)]["best_h"]
            a = root / f"{suite}_fixed_h{h}_s{seed}" / "test"
            b = root / f"{suite}_endpoint_s{seed}" / "test"
            fixed, endpoint = load_episodes(a), load_episodes(b)
            if fixed.keys() != endpoint.keys():
                raise ValueError(f"Reset sets differ for {suite} seed {seed}")
            if suite == "rlbench_contact_rich":
                mismatches = sum(fixed[k]["initial_state_sha256"] != endpoint[k]["initial_state_sha256"]
                                 for k in fixed)
                failed.append(dict(suite=suite, seed=seed, resets=len(fixed),
                                   initial_rgb_mismatches=mismatches, included_in_e2=False))
                continue
            computed = list(paired_rows(fixed, endpoint))
            name = "long" if (suite, seed) == ("libero_10", 42) else f"{suite}_s{seed}"
            with (root / f"{name}_paired.csv").open() as stream:
                if list(csv.DictReader(stream)) != [{k: str(v) for k, v in r.items()} for r in computed]:
                    raise ValueError(f"Stored and recomputed summaries differ for {name}")
            for key, x in sorted(fixed.items()):
                y = endpoint[key]
                if x["task_id"] != y["task_id"]:
                    raise ValueError("Task ID mismatch")
                matched.append(dict(suite=suite, train_seed=seed, horizon=h, task_id=x["task_id"],
                                    task=x["task"], eval_seed=x["seed"], reset=x["episode_index"],
                                    initial_state_sha256=x["initial_state_sha256"],
                                    fixed_success=int(x["success"]), endpoint_success=int(y["success"]),
                                    fixed_video=videos[(a / x["video"]).relative_to(root).as_posix()],
                                    endpoint_video=videos[(b / y["video"]).relative_to(root).as_posix()]))
    write_csv(out / "videos.csv", inventory)
    write_csv(out / "paired_episodes.csv", matched)
    write_csv(out / "rlbench_reset_audit.csv", failed)
    print(len(inventory), sum(row["bytes"] for row in inventory), len(matched), failed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    export(args.root, args.out)
