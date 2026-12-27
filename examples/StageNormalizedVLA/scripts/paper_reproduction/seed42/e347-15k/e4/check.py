import json
import shlex
import sys
from pathlib import Path

D = Path(__file__).resolve().parent
P = D.parents[2]


def verify(ok, msg):
    if not ok:
        raise ValueError(msg)


def planned(s, v):
    name = f"{s}_{v}_s42"
    ck = P / "Checkpoints/e4-15k" / name
    cmd = shlex.split((D / f"{s}-{v}.cmd").read_text())
    o = {k[2:]: json.loads(x) for k, x in (a.split("=", 1) for a in cmd if a.startswith("--") and "=" in a)}
    verify(json.loads((D / f"{s}-{v}.assets").read_text())["ok"], name)
    verify(
        o["run_id"] == name
        and o["seed"] == 42
        and o["trainer.max_train_steps"] == 15000
        and Path(o["run_root_dir"]) == ck.parent.resolve(),
        name,
    )
    flow = v not in ["uniform", "coarse"]
    verify(o["framework.stage_world_model.dynamics_loss_weight"] == (0.1 if flow else 0), name)
    if flow:
        verify(
            o["framework.stage_flow_optimization.enabled"]
            and o["framework.stage_flow_optimization.reward_weighting"] == (v == "reward_only")
            and o["framework.stage_flow_optimization.proximal_weight"] == (0.05 if v == "prox_only" else 0),
            name,
        )
    else:
        verify(
            not o["framework.stage_flow_optimization.enabled"]
            and Path(o["datasets.vla_data.stage_annotations.path"]) == D / f"{s}-{v}.jsonl",
            name,
        )
        lengths = {
            r["episode_index"]: r["length"]
            for r in map(
                json.loads,
                (P / "Datasets/LEROBOT_LIBERO_DATA" / f"{s}_no_noops_1.0.0_lerobot/meta/episodes.jsonl").open(),
            )
        }
        cursors = {k: 0 for k in lengths}
        for a in map(json.loads, (D / f"{s}-{v}.jsonl").open()):
            k = a["trajectory_id"]
            verify(cursors[k] == a["start"] <= a["end"], (name, k))
            cursors[k] = a["end"] + 1
        verify(lengths == cursors, name)
    return ck, o


if len(sys.argv) == 1:
    for s in ["libero_goal", "libero_10"]:
        for v in ["neither", "reward_only", "prox_only", "uniform", "coarse"]:
            print(planned(s, v)[0].name, "OK")
    sys.exit()
s, v, phase = sys.argv[1:]
ck, o = planned(s, v)
model = ck / "final_model/pytorch_model.pt"
o.pop("trainer.is_resume")
o["num_processes"] = 1
verify(json.loads((ck / "paper_recipe.json").read_text()) == o, ck)
last = json.loads((ck / "summary.jsonl").read_text().splitlines()[-1])
verify(last["event"] == "training_complete" and last["steps"] == 15000 and model.stat().st_size > 1_000_000_000, ck)
if phase == "model":
    sys.exit()
out = P / "evaluations/e4-15k" / ck.name / "test"


def load(root):
    data = list(map(json.loads, (root / "episode_results.jsonl").open()))
    rows = {(r["task_id"], r["episode_index"]): r for r in data}
    verify(len(data) == 400 and set(rows) == {(t, i) for t in range(10) for i in range(10, 50)}, root)
    return rows


ref = load(P / "evaluations/paper-15k-1b7e827" / f"{s}_endpoint_s42/test")
rows = load(out)
for k, r in rows.items():
    verify(
        r["task_suite"] == s
        and r["seed"] == 7
        and Path(r["checkpoint"]).resolve() == model.resolve()
        and (out / r["video"]).stat().st_size > 0
        and ref[k]["initial_state_sha256"] == r["initial_state_sha256"],
        k,
    )
(D / f"{s}-{v}.result.json").write_text(
    json.dumps(dict(name=ck.name, n=len(rows), success=sum(r["success"] for r in rows.values()), output=str(out))) + "\n"
)
