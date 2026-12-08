"""Plot temporal-context, HMM reproducibility, confusion and difference controls."""

from pathlib import Path
import csv
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "source_data"
BLUE, ORANGE, DARK = "#247B94", "#CA7951", "#25333D"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 7,
        "axes.titlesize": 8,
        "axes.labelsize": 7,
        "xtick.labelsize": 6,
        "ytick.labelsize": 6,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.facecolor": "white",
        "text.color": DARK,
    }
)


def read(name):
    with (D / name).open() as f:
        return list(csv.DictReader(f))


fig = plt.figure(figsize=(180 / 25.4, 138 / 25.4))


def heading(x, y, letter, title):
    fig.text(x, y, letter, weight="bold", fontsize=10)
    fig.text(x + 0.035, y, title, weight="bold", fontsize=8)


heading(0.065, 0.955, "a", "Temporal context")
rows = read("window_accuracy.csv")
a = fig.add_axes([0.14, 0.64, 0.245, 0.265])
windows = [1, 3, 5, 10, 20, 50]
for method, label, color, marker in [
    ("history", "History", BLUE, "o"),
    ("repeat", "Repeated frame", ORANGE, "s"),
]:
    selected = []
    for window in windows:
        matches = [
            r
            for r in rows
            if r["method"] == method and int(r["window_frames"]) == window and r["subset"] == "all"
        ]
        if len(matches) != 1:
            raise ValueError(f"Expected one all-frame accuracy for {method}, window {window}")
        selected.append(matches[0])
    a.errorbar(
        np.arange(len(windows)) + (-0.065 if method == "history" else 0.065),
        [100 * float(r["participant_mean"]) for r in selected],
        yerr=[100 * float(r["participant_sd"]) for r in selected],
        fmt=marker + "-",
        ms=3,
        color=color,
        lw=1,
        elinewidth=0.7,
        capsize=2,
        label=label,
    )
a.set(
    xticks=np.arange(len(windows)),
    xticklabels=windows,
    xlabel="Window (frames)",
    ylabel="Accuracy (%)",
    ylim=(40, 85),
    yticks=[40, 60, 80],
)
a.legend(loc="lower right", frameon=False, fontsize=6, handlelength=1.4)

heading(0.555, 0.955, "b", "HMM initialization sensitivity")
rows = [r for r in read("hmm_reliability_pairs.csv") if r["comparison"] == "initialization"]
values = 100 * (1 - np.array([float(r["argmax_agreement"]) for r in rows]))
a = fig.add_axes([0.66, 0.64, 0.245, 0.265])
a.scatter(np.linspace(-0.2, 0.2, len(values)), values, s=17, color=ORANGE, zorder=3)
a.errorbar(0.6, values.mean(), yerr=values.std(ddof=1), fmt="D", color=DARK, ms=4, capsize=3)
a.set(
    xticks=[0, 0.6],
    xticklabels=["Pairs", "Mean"],
    xlim=(-0.4, 0.85),
    ylim=(0, 105),
    ylabel="Different state assignments (%)",
    xlabel=f"{len(values)} initialization pairs",
)
a.axhline(50, ls=":", color="#777777", lw=0.6)
k = int(values.argmax())
a.annotate(
    f"{values[k]:.1f}%",
    xy=(np.linspace(-0.2, 0.2, len(values))[k], values[k]),
    xytext=(0.15, 0.86),
    textcoords="axes fraction",
    fontsize=7,
    arrowprops={"arrowstyle": "-", "lw": 0.7, "color": DARK},
)

heading(0.065, 0.485, "c", "Confusion on six-fit agreement frames")
rows = read("consensus_confusion.csv")
cm = np.array([float(r["row_fraction"]) for r in rows]).reshape(12, 12)
a = fig.add_axes([0.13, 0.105, 0.28, 0.32])
m = a.imshow(cm * 100, cmap="Blues", vmin=0, vmax=100, aspect="auto")
a.set(
    xticks=np.arange(12),
    yticks=np.arange(12),
    xticklabels=np.arange(1, 13),
    yticklabels=np.arange(1, 13),
    xlabel="Decoded state",
    ylabel="HMM state",
)
a.tick_params(length=0, labelsize=5.5)
for k in range(12):
    a.text(
        k,
        k,
        f"{100 * cm[k, k]:.0f}",
        ha="center",
        va="center",
        fontsize=5.5,
        color="white" if cm[k, k] > 0.55 else DARK,
    )
cb = fig.colorbar(m, cax=fig.add_axes([0.43, 0.105, 0.013, 0.32]))
cb.set_label("Row fraction (%)", fontsize=6.5)

heading(0.555, 0.485, "d", "Changes between consecutive frames")
inputs = np.load(D / "displacement_plot_inputs.npz")
rows = {r["condition"]: r for r in read("violin_statistics.csv")}
stats = [
    {k: float(v) for k, v in rows[name].items() if k != "condition"}
    for name in ["nontransition", "transition"]
]
hist = inputs["participant_histograms"]
edges = inputs["bin_edges"]
centres = (edges[:-1] + edges[1:]) / 2
kernel = np.exp(-0.5 * (np.arange(-7, 8) / 1.5) ** 2)
kernel /= kernel.sum()
dens = []
for j in range(2):
    n = hist[:, j].sum(1)
    ok = n > 0
    d = np.convolve((hist[ok, j] / n[ok, None]).mean(0) / 0.2, kernel, mode="same")
    d /= np.trapezoid(d, centres)
    dens.append(d)
dens = np.array(dens)
width = 0.34 * dens / dens.max()
a = fig.add_axes([0.665, 0.115, 0.245, 0.305])
boxes = []
for j, color in enumerate([BLUE, ORANGE]):
    r = stats[j]
    inside = (centres > r["minimum"]) & (centres < r["maximum"])
    y = np.r_[r["minimum"], centres[inside], r["maximum"]]
    w = np.r_[0, width[j, inside], 0]
    a.fill_betweenx(y, j - w, j + w, facecolor=color, alpha=0.45, edgecolor=color, lw=0.8)
    boxes.append(
        dict(
            q1=r["q25"],
            med=r["median"],
            q3=r["q75"],
            whislo=r["whisker_low"],
            whishi=r["whisker_high"],
            fliers=[],
        )
    )
    a.plot(
        j + 0.2,
        r["mean"],
        "D",
        ms=4,
        color="black",
        markeredgecolor="white",
        markeredgewidth=0.5,
        zorder=5,
    )
a.bxp(
    boxes,
    positions=[0, 1],
    widths=0.16,
    showfliers=False,
    patch_artist=True,
    manage_ticks=False,
    boxprops={"facecolor": "white", "edgecolor": "black", "linewidth": 0.7},
    medianprops={"color": "black", "linewidth": 1},
    whiskerprops={"color": "black", "linewidth": 0.7},
    capprops={"color": "black", "linewidth": 0.7},
)
a.set(
    xticks=[0, 1],
    xticklabels=["No state\ntransition", "State\ntransition"],
    xlim=(-0.55, 1.55),
    ylim=(0, max(10, 10 * np.ceil(max(r["maximum"] for r in stats) / 10))),
    ylabel="Difference between frames (a.u.)",
)
a.legend(
    handles=[
        Line2D([], [], marker="D", ls="", color="black", markersize=3, label="Mean"),
        Line2D([], [], lw=1, color="black", label="Median"),
    ],
    frameon=False,
    fontsize=6,
    loc="upper right",
    handlelength=1.2,
)
for ext in ["pdf", "svg", "png"]:
    fig.savefig(ROOT / f"Supplementary_Figure_4_reproducibility_and_controls.{ext}", dpi=300)
plt.close(fig)
