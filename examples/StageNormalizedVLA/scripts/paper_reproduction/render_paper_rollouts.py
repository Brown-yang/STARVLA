"""Render matched LIBERO rollouts without altering video content. All indices are zero-based."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import imageio.v2 as iio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

STAGES = ["Approach", "Contact", "Grasp", "Manipulate", "Transfer", "Release"]
COLORS = ["#3264a8", "#e7a520", "#008978", "#ab5990", "#dc532a", "#6951a1"]
INK = "#172738"
GRAY = "#476070"
PLOTS = {
    "libero_10": ("libero_long", [31, 47], [0, 80, 120, 240], 520),
    "libero_goal": ("libero_goal", [22, 12], [0, 40, 64, 120], 300),
}


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, items):
    with path.open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(items[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(items)


def load(root, video, pair, method):
    path = (root / video["path"]).resolve()
    if not path.is_relative_to(root) or video["status"] != "test":
        raise ValueError("Expected a test recording under the video root")
    if hashlib.sha256(path.read_bytes()).hexdigest() != video["sha256"]:
        raise ValueError(f"Bad digest for {path}")
    with (path.parent / "episode_results.jsonl").open() as f:
        rows = [r for r in map(json.loads, f) if r["video"] == path.name]
    if len(rows) != 1:
        raise ValueError(f"Expected one episode for {path}")
    r = rows[0]
    variant = f"fixed_h{pair['horizon']}" if method == "fixed" else method
    expected = f"{pair['suite']}_{variant}_s{pair['train_seed']}"
    if path.parent.parent.name != expected or Path(r["checkpoint"]).parents[1].name != expected:
        raise ValueError("Run ID mismatch")
    for field, key in [("task_suite", "suite"), ("task_id", "task_id"), ("task", "task"),
                       ("episode_index", "reset"), ("seed", "eval_seed"),
                       ("initial_state_sha256", "initial_state_sha256")]:
        if str(r[field]) != pair[key]:
            raise ValueError(f"Unmatched {field}")
    if int(r["success"]) != int(pair[method + "_success"]):
        raise ValueError("Outcome mismatch")
    trace = [(t["step_index"], t["predicted_stage_id"]) for t in r["stage_predictions"]]
    if not trace or any(not (0 <= t < r["steps"] and 0 <= s < len(STAGES)) for t, s in trace):
        raise ValueError("Missing or invalid predictions")
    return path, r, trace


def render(args, suite, video_index, pairs):
    name, resets, common, budget = PLOTS[suite]
    out = args.out
    frames_dir = out / "frames" / name
    frames_dir.mkdir(parents=True, exist_ok=True)
    frames, traces, rows = [], [], []
    for idx, reset in enumerate(resets):
        pair, = [r for r in pairs if r["suite"] == suite and int(r["reset"]) == reset
                 and r["task_id"] == "0" and r["train_seed"] == "42"]
        for method in ["fixed", "endpoint"]:
            video = video_index[pair[method + "_video"]]
            path, episode, trace = load(args.root, video, pair, method)
            last = episode["steps"]
            if not common[-1] < last <= budget:
                raise ValueError("Frame outside episode")
            targets = common + [last]
            with iio.get_reader(path, "ffmpeg") as reader:
                if reader.count_frames() != last + 1:
                    raise ValueError("Missing final observation")
                pixels = [reader.get_data(i) for i in targets]
            base = dict(suite=suite, panel="AB"[idx], method=method, reset=reset,
                        video_id=video["id"], train_seed=42, eval_seed=7, task_id=0)
            for i, image in zip(targets, pixels):
                filename = frames_dir / f'{video["id"]}_t{i:03d}.png'
                iio.imwrite(filename, image)
                frames.append(dict(**base, frame=i, terminal=int(i == last), success=int(episode["success"]),
                                   steps=last, sha256=video["sha256"], file=filename.relative_to(out).as_posix()))
            for t, s in trace:
                traces.append(dict(**base, step=t, predicted_stage_id=s, stage=STAGES[s]))
            label = f"Fixed-H ({pair['horizon']})" if method == "fixed" else "Endpoint"
            rows.append((label, episode["success"], last, pixels, trace))
    write_csv(out / f"{name}_frames.csv", frames)
    write_csv(out / f"{name}_tracker.csv", traces)
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    W, H = 514, 504
    fig = plt.figure(figsize=(W/72, H/72), facecolor="white")
    def text(x, y, string, size=8.4, color=INK, bold=False, align="left"):
        fig.text(x/W, 1-y/H, string, fontsize=size, color=color, ha=align,
                 va="center", weight="bold" if bold else "normal")
    def line(x, y, x2, y2, color="#c5d0d6", width=.55):
        fig.add_artist(Line2D([x/W,x2/W], [1-y/H,1-y2/H], color=color,
                              lw=width, transform=fig.transFigure))
    def box(x, y, w, h, color):
        fig.add_artist(Rectangle((x/W,1-(y+h)/H),w/W,h/H,facecolor=color,
                                 edgecolor="none",transform=fig.transFigure))
    side = 85
    columns = [69,157,245,333,427]
    text(3,7,"Action step",8.1,GRAY,True)
    for x, label in zip(columns, [str(t) for t in common] + ["Final frame"]):
        text(x+side/2,7,label,8.5,INK,True,"center")
    line(422.5,15,422.5,374)
    for j,(label, ok, last, pixels, _) in enumerate(rows):
        y = 16 + j * 88 + (7 if j>=2 else 0)
        if j==2:
            line(2,y-5,512,y-5)
        if j%2==0:
            text(3,y+9,f"{'AB'[j//2]}   Reset {resets[j//2]}",8.2,INK,True)
        text(3,y+34,label,8.5,INK,True)
        text(3,y+48,"Success" if ok else "Failure",8.3,"#006d60" if ok else "#ab361e",True)
        text(3,y+61,f"{last} steps",8,GRAY)
        for x, image in zip(columns,pixels):
            ax=fig.add_axes([x/W,1-(y+side)/H,side/W,side/H])
            ax.imshow(image,interpolation="none")
            ax.set_axis_off()
    line(2,378,512,378)
    text(3,389,"Online stage predictions",9,INK,True)
    text(512,389,"One mark per tracker output",7.8,GRAY,False,"right")
    start, end = 85, 503
    def at(step):
        return start + step*(end-start)/budget
    for i, t in enumerate([0,budget//4,budget//2,3*budget//4,budget]):
        line(at(t),400,at(t),454)
        text(at(t),462,str(t),7.6,GRAY,False,"center")
    for j,(label, _, last, _, trace) in enumerate(rows):
        y = 405+j*13+(3 if j>=2 else 0)
        text(3,y,'AB'[j//2],8,GRAY,True)
        text(16,y,label,8)
        line(start,y,at(last),y,"#dce3e7",1)
        for step,s in trace:
            line(at(step),y-3.6,at(step),y+3.6,COLORS[s],3.7)
        line(at(last),y-4,at(last),y+4,INK,.9)
    text(3,462,"Action step",7.8,GRAY)
    for x, color, stage in zip([3,101,186,258,360,446],COLORS,STAGES):
        box(x,481,7,7,color)
        text(x+11,484.5,stage,8.2)
    fig.savefig(out/f"{name}.pdf",dpi=300,metadata={"CreationDate":None})
    fig.savefig(out/f"{name}.png",dpi=300)
    fig.savefig(out/f"{name}_preview.png",dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path,help="Original paper-15k-1b7e827 evaluation directory")
    p.add_argument("report",type=Path,help="Directory with videos.csv and paired_episodes.csv")
    p.add_argument("out",type=Path)
    args=p.parse_args()
    args.root=args.root.resolve()
    videos={r["id"]:r for r in read_csv(args.report/"videos.csv")}
    pairs=read_csv(args.report/"paired_episodes.csv")
    for suite in PLOTS:
        render(args,suite,videos,pairs)
