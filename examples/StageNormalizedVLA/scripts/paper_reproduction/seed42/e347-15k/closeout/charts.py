import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

D = Path(__file__).resolve().parent
ink = "#162e43"
dim = "#466076"
blue = "#146f96"
teal = "#007567"
rust = "#b24122"
rule = "#dbe4ea"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.bottom": False,
        "axes.spines.left": False,
        "text.color": ink,
        "xtick.color": dim,
        "ytick.color": ink,
        "axes.labelcolor": dim,
    }
)


def read(p):
    with (D / p).open() as f:
        return list(csv.DictReader(f))


def save(f, name):
    for ext in ["pdf", "png"]:
        fn = D / f"{name}.{ext}"
        tmp = fn.with_suffix(".tmp")
        f.savefig(tmp, format=ext, dpi=190, facecolor="white")
        tmp.replace(fn)
    plt.close(f)


def head(f, title, note):
    f.text(0.037, 0.905, title, size=14, weight="bold")
    f.text(0.037, 0.837, note, size=9.4, color=dim)


def grid(ax):
    ax.tick_params(length=0, pad=5)
    ax.grid(axis="x", lw=0.65, color=rule)
    ax.set_axisbelow(True)


def tex(name, caption, cols, rows):
    content = [
        r"\begin{table}[htbp]",
        r"\centering\small",
        r"\caption{" + caption + "}",
        r"\label{tab:starvla-" + name + r"}",
        r"\begin{tabular}{l" + "r" * (len(cols) - 1) + "}",
        r"\hline",
    ]
    for i, row in enumerate([cols] + rows):
        content.append(" & ".join(map(str, row)) + r" \\")
        if i == 0:
            content.append(r"\hline")
    tmp = D / (name + ".tex.tmp")
    tmp.write_text("\n".join(content + [r"\hline", r"\end{tabular}", r"\end{table}"]) + "\n")
    tmp.replace(D / (name + ".tex"))


def e3():
    raw = [row for p in sorted((D.parent / "e3/speed").glob("*.json")) for row in json.loads(p.read_text())]
    assert len(raw) == 240
    data = {(r["suite"], r["condition"]): r for r in read("../e3/speed_summary.csv")}
    conditions = ["normal", "half", "double", "held"]
    names = ["Normal", "Half speed", "Double speed", "Held frames"]
    f = plt.figure(figsize=(8, 4.25))
    head(
        f,
        "E3   /   Sensitivity to observation history",
        "The current frame and target stay fixed. Each suite contributes 30 observations from 10 training demonstrations.",
    )
    t = []
    for i, (suite, label, col) in enumerate([("libero_goal", "Goal", teal), ("libero_10", "Long", blue)]):
        ax = f.add_axes([0.193 + 0.421 * i, 0.185, 0.292, 0.462])
        ax.set_title("LIBERO-" + label, fontsize=10, weight="bold", loc="left", pad=10, color=ink)
        ax.set(
            ylim=(-0.55, 3.55),
            xlim=(0, 21),
            xticks=[0, 5, 10, 15, 20],
            yticks=range(4),
            yticklabels=names[::-1] if not i else [""] * 4,
        )
        ax.xaxis.set_major_formatter("{x:.0f}%")
        grid(ax)
        ref = {(r["episode"], r["t"]): r for r in raw if r["suite"] == suite and r["condition"] == "normal"}
        for j, c in enumerate(conditions):
            batch = [r for r in raw if r["suite"] == suite and r["condition"] == c]
            assert len(batch) == len(ref) == 30
            count = sum(r["tracker"] != ref[r["episode"], r["t"]]["tracker"] for r in batch)
            pct = 100 * count / 30
            r = data[suite, c]
            assert np.isclose(pct, 100 * float(r["switch_vs_normal"])) and np.isclose(
                np.mean([a["endpoint_mse"] for a in batch]), float(r["mse"])
            )
            y = 3 - j
            ax.barh(y, pct, height=0.5, color=col)
            ax.text(pct + 0.5, y, f"{count}/30", va="center", size=8)
            t.append([label + " / " + names[j], f"{count}/30", f"{pct:.2f}", f"{float(r['mse']):.5f}"])
    f.text(0.037, 0.761, "Share of stage predictions that changed relative to normal history", weight="bold")
    f.text(
        0.037,
        0.039,
        "Offline diagnostic on the Endpoint model, seed 42. A change does not establish an error against human labels.",
        color=dim,
        fontsize=8.3,
    )
    save(f, "e3_history")
    tex(
        "e3_history",
        r"Offline history perturbations on training demonstrations. Changes relative to normal history and endpoint prediction error are reported at fixed current frames.",
        ["Suite / history", "Changed", "Change (\u005c\u005c%)".replace(chr(92) * 2, chr(92)), "Latent MSE"],
        t,
    )


def e7():
    data = read("../e7_followup/results.csv")
    files = list((D.parent / "e7").glob("drawer-*.json")) + list((D.parent / "e7_followup").glob("*/probe-*.json"))
    assert len(files) == 364
    tasks = [
        "open the middle drawer of the cabinet",
        "push the plate to the front of the stove",
        "put the bowl on the plate",
        "turn on the stove",
    ]
    names = ["Open drawer", "Push plate", "Place bowl", "Turn on stove"]
    f = plt.figure(figsize=(8, 4.65))
    head(
        f,
        "E7   /   Can rewards rank candidate actions?",
        "Eight candidates per state. The reference is uniform random selection from those same candidates.",
    )
    a = f.add_axes([0.235, 0.275, 0.29, 0.422])
    b = f.add_axes([0.625, 0.275, 0.32, 0.422])
    a.set_title("Pairwise agreement (%)", weight="bold", fontsize=9.5, loc="left", pad=8, color=ink)
    b.set_title("Top choice vs. random (pp)", weight="bold", fontsize=9.5, loc="left", pad=8, color=ink)
    a.set(xlim=(-4, 104), xticks=[0, 25, 50, 75, 100])
    b.set(xlim=(-53, 12), xticks=[-50, -30, -10, 0, 10])
    for ax, base in [(a, 50), (b, 0)]:
        grid(ax)
        ax.set(ylim=(-0.5, 3.5), yticks=range(4), yticklabels=[""] * 4)
        ax.axvline(base, color="#687c8c", ls="--", lw=1)
    t = []
    records = [json.loads(p.read_text()) for p in files]
    for j, task in enumerate(tasks):
        rows = [r for r in records if r["task"] == task]
        assert len(set(r["state"] for r in rows)) == len(rows)
        for i, (method, label, col, symbol) in enumerate(
            [("pred", "Predicted", teal, "o"), ("measured", "Observed", rust, "s")]
        ):
            r = next(k for k in data if k["task"] == task and k["method"] == method)
            assert r["done"] == "True" and int(r["scored"]) == len(rows)
            comp = int(r["comparable"])
            q = [x[method + "_quality"] for x in rows]
            pairs = [x["pair_accuracy"] for x in q if x["pair_accuracy"] is not None]
            assert len(pairs) == comp and np.isclose(np.mean(pairs), float(r["pair_accuracy"]))
            assert np.isclose(np.mean([x["top_success"] - x["random_success"] for x in q]), float(r["top_minus_random"]))
            if not i:
                a.text(-0.07, 3 - j + 0.09, names[j], ha="right", va="center", transform=a.get_yaxis_transform(), size=9)
                a.text(
                    -0.07,
                    3 - j - 0.20,
                    f"{comp} / {len(rows)}",
                    ha="right",
                    va="center",
                    transform=a.get_yaxis_transform(),
                    color=dim,
                    fontsize=8,
                )
            y = 3 - j + 0.13 - 0.26 * i
            for ax, k in [(a, "pair_accuracy"), (b, "top_minus_random")]:
                x = 100 * float(r[k])
                if r[k + "_lo"]:
                    ax.hlines(y, 100 * float(r[k + "_lo"]), 100 * float(r[k + "_hi"]), lw=1.65, color=col)
                    ax.plot(x, y, symbol, color=col, ms=4.8)
                else:
                    ax.plot(x, y, symbol, mfc="white", mec=col, ms=4.8)
            t.append(
                [
                    names[j],
                    label,
                    f"{comp}/{len(rows)}",
                    f"{100 * float(r['pair_accuracy']):.2f}",
                    f"{100 * float(r['top_minus_random']):+.2f}",
                ]
            )
    f.legend(
        [Line2D([], [], c=teal, marker="o", ms=5), Line2D([], [], c=rust, marker="s", ms=5)],
        ["Predicted next state", "Observed next state"],
        loc="lower left",
        bbox_to_anchor=(0.025, 0.739),
        ncol=2,
        frameon=False,
        fontsize=9,
    )
    f.text(
        0.037,
        0.128,
        "Counts show comparable / total states. Agreement uses comparable states only. Top-choice gain uses all states.",
        fontsize=8.2,
        color=dim,
    )
    f.text(
        0.037,
        0.076,
        "Intervals resample source demonstrations (95%). Open marks have only one comparable state and no interval.",
        fontsize=8.2,
        color=dim,
    )
    f.text(
        0.037,
        0.024,
        "Terminal-window probe only. Candidate blocks are perturbations of demonstrations, evaluated over eight steps.",
        fontsize=8.2,
        color=dim,
    )
    save(f, "e7_ranking")
    tex(
        "e7_ranking",
        r"Terminal-window probes on LIBERO-Goal. Pairwise agreement uses comparable states. Gain is the success-rate difference against random selection across all states. Only one bowl-placement state is comparable.",
        ["Task", "Next state", "States (usable/all)", "Agreement (\\%)", "Gain (pp)"],
        t,
    )


if __name__ == "__main__":
    e3()
    e7()
