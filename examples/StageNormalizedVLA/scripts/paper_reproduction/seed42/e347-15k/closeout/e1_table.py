import csv

from charts import D, dim, head, ink, plt, read, save, tex
from matplotlib.colors import LinearSegmentedColormap

root = D.parents[2] / "evaluations"
stages = {}
cover = {}
for folder in [
    root / "paper-15k-1b7e827/e1-stages",
    root / "e1-stages/libero_spatial",
    root / "e1-stages/libero_object",
]:
    for r in read(folder / "coverage.csv"):
        cover[r["dataset"]] = r
    for r in read(folder / "stage_duration_crossing.csv"):
        if r["stage"] == "all":
            stages[r["dataset"]] = r
rows = []
matrix = []
labels = []
sources = []
for s, title in [("spatial", "Spatial"), ("object", "Object"), ("goal", "Goal"), ("10", "Long")]:
    k = f"libero_{s}_no_noops_1.0.0_lerobot"
    c = cover[k]
    r = stages[k]
    assert c["eligible_frames"] == r["eligible_frames"] and c["frames"] == c["annotated_frames"]
    p = [float(r["h%d_cross_pct" % x]) for x in [4, 8, 16, 32]]
    assert 0 <= p[0] <= p[1] <= p[2] <= p[3] <= 100
    matrix.append(p)
    labels.append(title)
    rows.append([title, f"{float(r['duration_median']):g}", f"{float(r['iqr']):g}"] + [f"{x:.2f}" for x in p])
    sources.append({**c, **r})
with (D / "e1_stages.csv").open("w") as out:
    w = csv.DictWriter(out, fieldnames=list(sources[0]))
    w.writeheader()
    w.writerows(sources)
tex(
    "e1_stages",
    r"Stage duration and boundary crossing in annotated training demonstrations. Median and IQR are in frames. The last four columns are crossing rates (\%) among eligible frames, computed from annotations.",
    ["Suite", "Median", "IQR", "H=4", "H=8", "H=16", "H=32"],
    rows,
)
f = plt.figure(figsize=(8, 4.1))
head(
    f,
    "E1   /   Stage boundaries in training demonstrations",
    "Share of eligible frames whose fixed-horizon target falls beyond the current annotated stage.",
)
a = f.add_axes([0.17, 0.155, 0.78, 0.53])
a.imshow(
    matrix,
    aspect="auto",
    cmap=LinearSegmentedColormap.from_list("teal", ["#f1f8fa", "#9edbd3", "#025b58"]),
    vmin=0,
    vmax=90,
)
a.set(xticks=range(4), yticks=range(4), xticklabels=["H = 4", "H = 8", "H = 16", "H = 32"], yticklabels=labels)
a.xaxis.tick_top()
a.tick_params(length=0, pad=6)
for i, values in enumerate(matrix):
    for j, x in enumerate(values):
        a.text(j, i, f"{x:.2f}%", ha="center", va="center", color="white" if x > 70 else ink, weight="bold")
f.text(
    0.037,
    0.048,
    "All horizons share the same eligible frames. This statistic requires no additional model training.",
    color=dim,
    size=8.5,
)
save(f, "e1_stages")
