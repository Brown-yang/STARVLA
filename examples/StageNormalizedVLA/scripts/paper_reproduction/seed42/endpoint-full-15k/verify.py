import json
import sys
from pathlib import Path


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def read(p):
    return json.loads(p.read_text())


variant, suite, root, phase, *args = sys.argv[1:]
root = Path(root)
name = f"{suite}_{variant}_s42"
model = root / name / "final_model/pytorch_model.pt"
bc = root / (suite + "_bc_s42") / "final_model/pytorch_model.pt"
for w in [bc] if phase == "bc" else [bc, model]:
    d = w.parent.parent
    recipe = read(d / "paper_recipe.json")
    last = json.loads((d / "summary.jsonl").read_text().splitlines()[-1])
    require(
        w.stat().st_size > 1_000_000_000
        and recipe["run_id"] == d.name
        and recipe["seed"] == 42
        and recipe["trainer.max_train_steps"] == 15000
        and recipe["datasets.vla_data.data_mix"] == suite
        and last["event"] == "training_complete"
        and last["steps"] == 15000,
        d,
    )
    if w == model:
        require(
            recipe["framework.stage_world_model.target_mode"] == "stage_completion"
            and recipe["framework.stage_flow_optimization.enabled"] == (variant == "full")
            and recipe["framework.stage_world_model.dynamics_loss_weight"] == (0.1 if variant == "full" else 0.0)
            and Path(recipe["trainer.pretrained_checkpoint"]).resolve() == bc.resolve(),
            recipe,
        )
if phase in ("bc", "model"):
    print("verified", suite, phase, "seed=42 steps=15000")
    sys.exit()
out, start, count = Path(args[0]), int(args[1]), int(args[2])
rl = suite == "rlbench_contact_rich"
tasks = ["plug_charger_in_power_supply", "stack_blocks"] if rl else range(10)
expected = {(t, i) for t in tasks for i in range(start, start + count)}
if rl:
    meta = read(out / "evaluation.json")
    require(meta["protocol_version"] == 2 and meta["max_steps"] == 200, meta)
    rows = [read(out / f"{t}_{i:04d}.json") for t, i in sorted(expected)]
else:
    rows = list(map(json.loads, (out / "episode_results.jsonl").read_text().splitlines()))
    require(all(r["task_suite"] == suite for r in rows), suite)
require(
    len(rows) == len(expected) and {(r["task" if rl else "task_id"], r["episode_index"]) for r in rows} == expected, out
)
for r in rows:
    require(
        r["seed"] == 7
        and Path(r["checkpoint"]).resolve() == model.resolve()
        and r["initial_state_sha256"]
        and (out / r["video"]).stat().st_size > 0,
        (out, r["episode_index"]),
    )
report = dict(
    suite=suite,
    train_seed=42,
    eval_seed=7,
    variant=variant,
    steps=15000,
    checkpoint=str(model),
    split=phase,
    episodes=len(rows),
    successes=sum(r["success"] for r in rows),
    output=str(out),
)
if (Path(__file__).parent.parent / "fixed-h8-15k" / f"{suite}-test.json").exists():
    fixed = Path(read(Path(__file__).parent.parent / "fixed-h8-15k" / f"{suite}-test.json")["output"])
    if rl:
        reference = [read(fixed / f"{t}_{i:04d}.json") for t, i in sorted(expected)]
    else:
        reference = list(map(json.loads, (fixed / "episode_results.jsonl").read_text().splitlines()))

    def ids(data):
        return {(r["task" if rl else "task_id"], r["episode_index"]): r["initial_state_sha256"] for r in data}

    require(ids(reference) == ids(rows), f"Initial states differ from H8 at {out}")
    report["matched_h8"] = len(rows)
print(json.dumps(report))
(Path(__file__).parent / f"{suite}-{variant}-{phase}.json").write_text(json.dumps(report, indent=2) + "\n")
