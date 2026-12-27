import csv
import json
import os
from pathlib import Path
from statistics import mean

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

D = Path(__file__).resolve().parent
R = D.parents[1]
suites = {
    "libero_spatial": "Spatial",
    "libero_object": "Object",
    "libero_goal": "Goal",
    "libero_10": "Long",
    "rlbench_contact_rich": "RLBench",
}
lib = list(suites)[:4]
methods = {"fixed_h8": "Fixed-H=8", "endpoint": "Semantic Endpoint", "full": "Full"}
main = {(r["suite"], r["variant"]): r for r in csv.DictReader((D / "main.csv").open())}
assert len(main) == 15 and sum(int(r["n"]) for r in main.values()) == 4920
fmt = lambda n: f"{n:.2f}"


def pct(s, m):
    return float(main[s, m]["success_pct"])


table = [
    r"\begin{table}[htbp]",
    r"\centering\small",
    r"\caption{Simulation success rates (\%) at 15,000 steps. Training seed 42, evaluation seed 7. Each LIBERO suite uses 400 paired resets per method. RLBench uses 40 and is excluded from the LIBERO mean.}",
    r"\label{tab:starvla-s42-main}",
    r"\begin{tabular}{lrrr}",
    r"\hline",
    r"Suite & Fixed-$H{=}8$ & Semantic Endpoint & Full \\",
    r"\hline",
]
for s in lib + ["mean", "rlbench_contact_rich"]:
    if s in ["mean", "rlbench_contact_rich"]:
        table.append(r"\hline")
    label = "LIBERO mean" if s == "mean" else suites[s]
    table.append(
        " & ".join([label] + [fmt(mean(pct(t, m) for t in lib) if s == "mean" else pct(s, m)) for m in methods]) + r" \\"
    )
(D / "main.tex").write_text("\n".join(table + [r"\hline", r"\end{tabular}", r"\end{table}"]) + "\n")
pairs = {
    (r["suite"], r["comparison"]): r
    for r in csv.DictReader((D.parent / "paired/comparisons.csv").open())
    if r["baseline"] == "fixed_h8"
}
mpl.rcParams.update(
    {
        "font.size": 9,
        "pdf.fonttype": 42,
        "font.family": "DejaVu Sans",
        "text.color": "#192d43",
        "axes.labelcolor": "#192d43",
    }
)
fig, ax = plt.subplots(figsize=(7, 3.65))
fig.subplots_adjust(left=0.155, right=0.78, bottom=0.24, top=0.78)
fig.text(0.027, 0.926, "LIBERO   /   Difference from Fixed-H=8", fontsize=14, weight="bold")
fig.text(0.028, 0.848, "Paired success rate differences in percentage points", fontsize=9)
fig.text(0.824, 0.845, "Difference", fontsize=8, weight="bold")
ax.set_xlim(-14, 14)
ax.set_ylim(-0.5, 3.5)
ax.set_xticks(range(-12, 13, 4))
ax.set_yticks(range(4), [suites[s] for s in lib[::-1]])
ax.tick_params(length=0, pad=6)
ax.spines[:].set_visible(False)
ax.grid(axis="x", color="#e5ebee", lw=0.8)
ax.axvline(0, color="#6a7682", lw=1.0)
for i, (v, col, mark) in enumerate([("endpoint", "#006e75", "o"), ("full", "#bb4924", "D")]):
    for y, s in enumerate(lib[::-1]):
        a = pairs[s, v]
        x, lo, hi = [float(a[k]) for k in ["delta_pp", "lower95_pp", "upper95_pp"]]
        yy = y + 0.135 - 0.27 * i
        ax.errorbar(
            x,
            yy,
            xerr=[[x - lo], [hi - x]],
            color=col,
            fmt=mark,
            ms=4.8,
            capsize=2.5,
            lw=1.45,
            label=methods[v] if y == 0 else None,
        )
        ax.text(16.4, yy, f"{x:+.2f}" if x else "0.00", ha="left", va="center", color=col, weight="bold", fontsize=8)
ax.legend(loc="upper left", bbox_to_anchor=(-0.19, -0.12), frameon=False, ncol=2, handlelength=1.5)
fig.text(
    0.028,
    0.032,
    "95% paired bootstrap intervals within tasks    /    400 resets per suite    /    Training seed 42 only",
    fontsize=8,
    color="#435568",
)
fig.savefig(D / "main_effects.pdf")
fig.savefig(D / "main_effects.png", dpi=200)
# Prespecify examples by outcome pattern and ordered task/reset, without quality-based selection.
items = []
selected = []
for s in suites:
    data = {}
    for v in methods:
        f = R / (
            "fixed-h8-15k/" + s + "-test.json" if v == "fixed_h8" else "endpoint-full-15k/" + s + "-" + v + "-test.json"
        )
        folder = Path(json.loads(f.read_text())["output"])
        seq = (
            list(map(json.loads, (folder / "episode_results.jsonl").open()))
            if s in lib
            else [json.loads(x.read_text()) for x in folder.glob("*_????.json")]
        )
        for r in seq:
            k = (r["task"], r["episode_index"])
            d = data.setdefault(k, dict(suite=s, task=k[0], reset=k[1], fingerprint=r["initial_state_sha256"]))
            assert d["fingerprint"] == r["initial_state_sha256"] and v not in d
            movie = folder / r["video"]
            assert movie.stat().st_size > 0, movie
            d[v] = int(r["success"])
            d[v + "_video"] = os.path.relpath(movie, D)
    seen = set()
    for k, d in sorted(data.items()):
        outcome = tuple(d[v] for v in methods)
        items.append(d)
        if outcome not in seen:
            seen.add(outcome)
            selected.append(d)
assert len(items) == 1640
for name, rows in [("all_resets", items), ("video_selection", selected)]:
    with (D / (name + ".csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
print(
    len(items),
    "matched triples;",
    len(selected),
    "sample triples;",
    len({d[v + "_video"] for d in items for v in methods}),
    "distinct videos",
)
