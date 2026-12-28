import sys
import time
import zipfile

import numpy as np
from charts import D, dim, head, ink, plt, read, save, teal, tex
from matplotlib.patches import Rectangle


def update():
    done = {(r["suite"], r["variant"]): r for r in read("e4.csv") if r["status"] == "verified"}
    deltas = {(r["suite"], r["variant"]): r for r in read("e4_paired.csv")}
    if done.keys() != deltas.keys():
        return -1
    base = {(r["suite"], r["variant"]): r for r in read("main.csv")}
    suites = ["libero_goal", "libero_10"]
    groups = [
        ("Reward weighting and proximal constraint", ["full", "neither", "reward_only", "prox_only"]),
        ("Stage segmentation", ["endpoint", "uniform", "coarse"]),
    ]
    labels = {
        "full": "Full",
        "neither": "Neither term",
        "reward_only": "Reward only",
        "prox_only": "Proximal term only",
        "endpoint": "Semantic Endpoint",
        "uniform": "Uniform",
        "coarse": "Coarse",
    }
    f = plt.figure(figsize=(8, 5.25))
    head(
        f,
        "E4   /   Component ablations",
        f"{len(done)} of 10 ablation tests verified    /    400 resets per test    /    15,000 training steps    /    Seed 42",
    )
    ax = f.add_axes([0.036, 0.12, 0.928, 0.66])
    ax.set(xlim=(0, 1), ylim=(-0.5, 9.8))
    ax.axis("off")
    for x, title in [(0.01, "Model"), (0.50, "Goal"), (0.68, "Long"), (0.885, "Difference")]:
        ax.text(x, 9.25, title, weight="bold", ha="left" if x == 0.01 else "center", va="center")
    rows = []
    for j, (g, variants) in enumerate(groups):
        y = 8.3 if j == 0 else 3.25
        ax.add_patch(Rectangle((0, y - 0.38), 1, 0.76, color="#eaf1f5"))
        ax.text(0.01, y, g, weight="bold", va="center")
        ax.text(0.98, y, "Reference: " + labels[variants[0]], ha="right", va="center", size=8, color=dim)
        for k, v in enumerate(variants):
            yp = y - 1 - k * 0.94
            ax.text(0.01, yp, labels[v], va="center", weight="bold" if k == 0 else "normal")
            values = []
            diff = []
            for s, x in zip(suites, [0.50, 0.68]):
                r = base[s, v] if not k else done.get((s, v))
                if r is None:
                    values.append("--")
                    diff.append("–")
                    ax.text(x, yp, "Pending", ha="center", va="center", color="#667686", size=8)
                else:
                    pct = float(r["success_pct"])
                    assert (
                        r["status"] == "verified"
                        and int(r["n"]) == 400
                        and np.isclose(pct, int(r["success"]) / 4 if "success" in r else int(r["successes"]) / 4)
                    )
                    values.append(f"{pct:.2f}")
                    ax.text(x, yp, f"{pct:.2f}%", ha="center", va="center", color=teal if k == 0 else ink, weight="bold")
                    if k:
                        d = deltas[s, v]
                        assert d["reference"] == variants[0] and np.isclose(
                            pct - float(base[s, variants[0]]["success_pct"]), float(d["delta_pp"])
                        )
                        diff.append(f"{float(d['delta_pp']):+.2f}")
            ax.text(0.885, yp, "Base" if k == 0 else "  /  ".join(diff), color=dim, size=8.4, ha="center", va="center")
            rows.append([labels[v]] + values)
    f.text(
        0.037,
        0.06,
        "Differences are in percentage points relative to the reference in each section, shown as Goal / Long.",
        size=8.5,
        color=dim,
    )
    f.text(
        0.037,
        0.022,
        "Dynamics loss weight is 0.1 for the first section and 0 for the second."
        + (" Pending tests are excluded." if len(done) < 10 else ""),
        size=8.5,
        color=dim,
    )
    save(f, "e4_ablation")
    tex(
        "e4_ablation",
        r"Ablation success rates (\%) on 400 resets per suite. Seed 42. The first four rows use dynamics weight 0.1, the last three use 0."
        + (" Dashes indicate pending results." if len(done) < 10 else ""),
        ["Variant", "Goal", "Long"],
        rows,
    )
    return len(done)


def pack():
    files = [
        "e1_stages.csv",
        "main-video-audit.json",
        "main.csv",
        "main.tex",
        "main_effects.png",
        "main_effects.pdf",
        "e4.csv",
        "e4_paired.csv",
        "../paired/comparisons.csv",
        "../paired/tasks.csv",
        "../paired/outcomes.csv",
        "../e3/speed_summary.csv",
        "../e3/diagnostics.csv",
        "../e7_followup/results.csv",
        "video_selection.csv",
        "all_resets.csv",
        "NOTES.md",
    ]
    files.extend(
        k + "." + ext for k in ["e1_stages", "e3_history", "e4_ablation", "e7_ranking"] for ext in ["tex", "png", "pdf"]
    )
    tmp = D / "paper_results.tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for name in files:
            p = D / name
            z.write(p, p.name)
    with zipfile.ZipFile(tmp) as z:
        assert z.testzip() is None and len(z.namelist()) == len(files)
    tmp.replace(D / "paper_results.zip")


if __name__ == "__main__":
    prev = None
    while True:
        key = tuple((D / f).stat().st_mtime_ns for f in ["e4.csv", "e4_paired.csv"])
        if key != prev:
            n = update()
            if n >= 0:
                pack()
                prev = key
                print(time.strftime("%FT%T%z"), n, "verified. Updated E4 and paper_results.zip", flush=True)
                if n == 10:
                    break
        if "--watch" not in sys.argv:
            break
        time.sleep(90)
