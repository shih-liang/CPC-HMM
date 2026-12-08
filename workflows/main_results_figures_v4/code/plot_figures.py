"""Publication figures from archived results and verified new aggregations."""

from pathlib import Path
import csv
import json
import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/hcp_main_figure_matplotlib")
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "source_data"
BLUE = "#247B94"
ORANGE = "#CA7951"
GRAY = "#939AA0"
DARK = "#25333D"
STATE = [
    "#4C78A8",
    "#F58518",
    "#54A24B",
    "#B279A2",
    "#E45756",
    "#72B7B2",
    "#1D6996",
    "#EDAD08",
    "#CC503E",
    "#94346E",
    "#0F8554",
    "#6F4070",
]
PAIRS = [(1, 9, 1), (7, 1, 1), (11, 5, 2), (4, 11, 4), (5, 6, 3), (9, 7, 1)]
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 7.5,
        "axes.labelsize": 7.2,
        "axes.titlesize": 8,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "lines.linewidth": 1.15,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
        "text.color": DARK,
        "axes.labelcolor": DARK,
        "axes.edgecolor": DARK,
        "xtick.color": DARK,
        "ytick.color": DARK,
    }
)


def read(name):
    with (DATA / name).open() as f:
        return list(csv.DictReader(f))


def one(rows, **keys):
    result = [r for r in rows if all(str(r[k]) == str(v) for k, v in keys.items())]
    assert len(result) == 1, keys
    return result[0]


def heading(fig, letter, title, x, y, size=8.7):
    fig.text(x, y, letter, fontweight="bold", fontsize=size + 1.3, va="bottom")
    fig.text(x + 0.024, y, title, fontweight="bold", fontsize=size, va="bottom")


def matrix(ax, a, cmap="magma", vmin=0, vmax=1, norm=None):
    a = np.asarray(a)
    ny, nx = a.shape
    kw = dict(cmap=cmap, edgecolors="face", linewidth=0.18, antialiased=False, rasterized=False)
    if norm is None:
        kw.update(vmin=vmin, vmax=vmax)
    else:
        kw["norm"] = norm
    m = ax.pcolormesh(np.arange(nx + 1) - 0.5, np.arange(ny + 1) - 0.5, a, **kw)
    ax.set(xlim=(-0.5, nx - 0.5), ylim=(ny - 0.5, -0.5))
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    return m


def cbar(fig, m, rect, label, ticks=None, horizontal=False):
    ax = fig.add_axes(rect)
    c = fig.colorbar(m, cax=ax, orientation="horizontal" if horizontal else "vertical", ticks=ticks)
    c.set_label(label, fontsize=6.5, labelpad=3)
    c.ax.tick_params(labelsize=6, length=2)
    c.outline.set_linewidth(0.4)
    if c.solids is not None:
        c.solids.set_rasterized(False)
        c.solids.set_edgecolor("face")
        c.solids.set_linewidth(0.18)
    return c


def save(fig, name):
    for ext in ["pdf", "svg", "png"]:
        fig.savefig(ROOT / f"{name}.{ext}", dpi=300)
    plt.close(fig)
    print("SAVED", name, flush=True)


def figure2():
    summary_path = DATA / "decoding_summary.json"
    if not summary_path.is_file():
        raise ValueError(
            "Figure 2 requires single-frame decoding_summary.json; regenerate its inputs."
        )
    summary = json.loads(summary_path.read_text())
    if summary.get("window_frames") != 1 or summary.get("selector") != "all_mse":
        raise ValueError(
            "Figure 2 requires one-frame decoding selected by all_mse; regenerate its inputs."
        )
    rank_rows = read("cpc_count_accuracy.csv")
    if not rank_rows or any(
        row.get("window_frames") != "1" or row.get("selector") != "all_mse" for row in rank_rows
    ):
        raise ValueError("Figure 2 rank accuracies must all use one frame and all_mse selection.")
    fig = plt.figure(figsize=(180 / 25.4, 200 / 25.4))
    profiles = np.load(DATA / "state_profiles.npz")
    example = read("Figure3_example_posteriors.csv")
    heading(fig, "a", "Network state fitting example", 0.065, 0.973, size=8)
    example_heading = list(fig.texts)
    example_axes = []
    for idx, stem in enumerate(["HMM", "CPCA30"]):
        ax = fig.add_axes([0.075, 0.878 - idx * 0.063, 0.815, 0.048])
        example_axes.append(ax)
        ax.set_facecolor(plt.get_cmap("magma")(0))
        values = np.array([[float(r[f"{stem}_state{k}"]) for r in example] for k in range(1, 13)])
        m = matrix(ax, values)
        ax.set(yticks=[0, 5, 11], yticklabels=["1", "6", "12"], xticks=[])
        ax.set_ylabel("HMM state" if idx == 0 else "CPC state", labelpad=3, fontsize=6)
        if idx == 1:
            ax.set(
                xticks=[-0.5, 49.5, 99.5, 149.5, 199.5],
                xticklabels=["0", "36", "72", "108", "144"],
            )
            ax.set_xlabel("Time within interval (s)", labelpad=2, fontsize=6.4)
    example_axes.append(cbar(fig, m, [0.909, 0.815, 0.012, 0.111], "Probability", [0, 0.5, 1]).ax)

    heading(fig, "b", "State-associated amplitude of all 30 CPCs", 0.065, 0.725, size=8)
    ax = fig.add_axes([0.075, 0.548, 0.815, 0.155])
    m = matrix(
        ax,
        profiles["six_fit_amplitude"],
        cmap="RdBu_r",
        norm=TwoSlopeNorm(vmin=0.75, vcenter=1, vmax=1.85),
    )
    ax.set(
        yticks=np.arange(12),
        yticklabels=np.arange(1, 13),
        xticks=np.arange(30),
        xticklabels=np.arange(1, 31),
        ylabel="HMM state",
        xlabel="CPC",
    )
    ax.tick_params(labelsize=6)
    ax.xaxis.label.set_size(6.5)
    ax.yaxis.label.set_size(6.5)
    cbar(fig, m, [0.909, 0.548, 0.012, 0.155], "Amplitude / run mean", [0.75, 1, 1.5, 1.85])

    heading(fig, "c", "State-associated phase of all 30 CPCs", 0.065, 0.486, size=8)
    z = profiles["six_fit_phase"]
    xx, yy = np.meshgrid(np.arange(1, 31), np.arange(1, 13))
    ax = fig.add_axes([0.075, 0.324, 0.815, 0.143])
    dots = ax.scatter(
        xx,
        yy,
        c=np.degrees(np.angle(z)),
        s=38 * abs(z),
        cmap="twilight",
        vmin=-180,
        vmax=180,
        linewidths=0,
    )
    ax.set(
        xlim=(0.5, 30.5),
        ylim=(12.6, 0.4),
        xticks=np.arange(1, 31),
        yticks=np.arange(1, 13),
        xlabel="CPC",
        ylabel="HMM state",
    )
    ax.tick_params(labelsize=6, length=0)
    ax.xaxis.label.set_size(6.5)
    ax.yaxis.label.set_size(6.5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    cbar(fig, dots, [0.909, 0.324, 0.012, 0.143], "Circular mean phase (°)", [-180, 0, 180])
    handles = [
        Line2D([], [], ls="", marker="o", color=DARK, markersize=np.sqrt(38 * r), label=f"{r:.1f}")
        for r in [0.2, 0.5, 0.8]
    ]
    fig.text(0.665, 0.493, "Phase concentration (R)", fontsize=5.6, color=DARK)
    phase_legend = fig.legend(
        handles=handles,
        ncol=3,
        loc="center",
        bbox_to_anchor=(0.777, 0.479),
        frameon=False,
        fontsize=5.3,
        handletextpad=0.2,
        columnspacing=0.7,
    )
    # Square data frames form the bottom row after the amplitude and phase panels.
    heading(fig, "d", "Single-frame decoding", 0.060, 0.260, size=7.7)
    ax = fig.add_axes([0.075, 0.060, 0.185, 0.1665])
    ax.axvline(30, color="#C3C9CD", ls=":", lw=0.7)
    for subset, label, color, marker in [
        ("all", "All frames", BLUE, "o"),
        ("six_fit", "Six-fit agreement", ORANGE, "s"),
    ]:
        ranks = [r for r in rank_rows if r["subset"] == subset]
        x = np.array([int(r["components"]) for r in ranks])
        y = np.array([float(r["participant_mean"]) * 100 for r in ranks])
        sd = np.array([float(r["participant_sd"]) * 100 for r in ranks])
        ax.errorbar(
            x,
            y,
            yerr=sd,
            fmt=marker + "-",
            color=color,
            ms=2.5,
            lw=1.0,
            elinewidth=0.7,
            capsize=1.8,
            capthick=0.7,
            label=label,
            zorder=3,
        )
    ax.legend(
        loc="lower right",
        fontsize=5.1,
        frameon=False,
        handlelength=1.6,
        handletextpad=0.4,
        borderaxespad=0.15,
        labelspacing=0.45,
    )
    ax.set(
        xlim=(0, 53),
        ylim=(0, 100),
        xticks=[0, 10, 20, 30, 40, 50],
        yticks=[0, 25, 50, 75, 100],
        xlabel="Complex CPCs",
        ylabel="Accuracy (%)",
    )
    ax.tick_params(axis="x", labelsize=5.5)
    ax.xaxis.label.set_size(6.3)
    ax.yaxis.label.set_size(6.3)
    heading(fig, "e", "All-frame confusion", 0.305, 0.260, size=7.7)
    rows = read("confusion.csv")
    cm = np.array([float(r["row_fraction"]) for r in rows]).reshape(12, 12)
    counts = np.array([int(one(rows, state=k, predicted_state=1)["support"]) for k in range(1, 13)])
    ax = fig.add_axes([0.323, 0.060, 0.170, 0.153])
    m = matrix(ax, cm * 100, cmap="Blues", vmax=100)
    ax.set(
        xticks=np.arange(12),
        yticks=np.arange(12),
        xticklabels=np.arange(1, 13),
        yticklabels=np.arange(1, 13),
        xlabel="Decoded state",
        ylabel="HMM state",
    )
    ax.xaxis.set_label_position("top")
    ax.tick_params(labelsize=4.9)
    ax.xaxis.label.set_size(6)
    ax.yaxis.label.set_size(6)
    for k in range(12):
        ax.text(
            k,
            k,
            f"{100 * cm[k, k]:.0f}",
            ha="center",
            va="center",
            fontsize=4.6,
            color="white" if cm[k, k] > 0.55 else DARK,
        )
    ax = fig.add_axes([0.507, 0.060, 0.027, 0.153])
    ax.barh(np.arange(12), counts / 1000, color="#7F8A92", height=0.65)
    ax.set(ylim=(11.5, -0.5), yticks=[], xticks=[0, 200], xlabel="n / 10³")
    ax.tick_params(labelsize=4.7)
    ax.xaxis.label.set_size(5.3)
    ax.spines["left"].set_visible(False)
    cb = cbar(fig, m, [0.338, 0.024, 0.140, 0.005], "", [0, 50, 100], True)
    cb.ax.tick_params(labelsize=5)
    cb.set_label("", fontsize=5.1, labelpad=1)

    heading(fig, "f", "Temporal context", 0.560, 0.260, size=7.7)
    rows = read("window_accuracy.csv")
    ax = fig.add_axes([0.603, 0.066, 0.151, 0.145])
    windows = [1, 3, 5, 10, 20, 50]
    for method, label, color, marker in [
        ("history", "History", BLUE, "o"),
        ("repeat", "Repeated frame", ORANGE, "s"),
    ]:
        selected = [one(rows, method=method, window_frames=w, subset="all") for w in windows]
        ax.errorbar(
            np.arange(6) + (-0.065 if method == "history" else 0.065),
            [100 * float(r["participant_mean"]) for r in selected],
            yerr=[100 * float(r["participant_sd"]) for r in selected],
            fmt=marker + "-",
            ms=2.1,
            color=color,
            lw=0.8,
            elinewidth=0.55,
            capsize=1.2,
            label=label,
        )
    ax.set(
        xticks=np.arange(6),
        xticklabels=windows,
        xlabel="Window (frames)",
        ylabel="Accuracy (%)",
        ylim=(40, 85),
        yticks=[40, 60, 80],
    )
    ax.tick_params(labelsize=5.2)
    ax.xaxis.label.set_size(6)
    ax.yaxis.label.set_size(6)
    ax.legend(
        loc="lower right",
        frameon=False,
        fontsize=4.9,
        handlelength=1.1,
        handletextpad=0.3,
        borderaxespad=0.1,
    )

    heading(fig, "g", "Amplitude and phase", 0.792, 0.260, size=7.0)
    rows = read("feature_accuracy.csv")
    ax = fig.add_axes([0.826, 0.066, 0.151, 0.145])
    for k, (name, color) in enumerate(
        [("amplitude", ORANGE), ("phase", "#8062A7"), ("complex", BLUE)]
    ):
        row = one(rows, method=name, subset="all")
        ax.errorbar(
            k,
            100 * float(row["participant_mean"]),
            yerr=100 * float(row["participant_sd"]),
            fmt="o",
            color=color,
            ms=3,
            elinewidth=0.8,
            capsize=2,
        )
    ax.set(
        xticks=[0, 1, 2],
        xticklabels=["Amplitude", "Phase", "Both"],
        ylabel="Accuracy (%)",
        ylim=(0, 100),
        yticks=[0, 25, 50, 75, 100],
        xlim=(-0.5, 2.5),
    )
    ax.tick_params(axis="x", labelsize=5.1, rotation=35, length=0)
    ax.tick_params(axis="y", labelsize=5.2)
    ax.yaxis.label.set_size(6)

    # Remove 12 mm of blank space around panel a, preserving all data-frame sizes.
    height_mm = 188
    vertical_scale = 200 / height_mm
    fig.set_figheight(height_mm / 25.4)
    for ax in fig.axes:
        box = ax.get_position()
        shift = 5.6 / 200 if ax in example_axes else 0
        ax.set_position(
            [box.x0, (box.y0 - shift) * vertical_scale, box.width, box.height * vertical_scale]
        )
    for text in fig.texts:
        x, y = text.get_position()
        shift = 12 / 200 if text in example_heading else 0
        text.set_position((x, (y - shift) * vertical_scale))
    phase_legend.set_bbox_to_anchor((0.777, 0.479 * vertical_scale))

    save(fig, "Figure_2_CPC_state_decoding")


if __name__ == "__main__":
    assert json.loads((DATA / "aggregation_complete.json").read_text())["status"] == "PASS"
    assert json.loads((DATA / "comparison_complete.json").read_text())["status"] == "PASS"
    figure2()
