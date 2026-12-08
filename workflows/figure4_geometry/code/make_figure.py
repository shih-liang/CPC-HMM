"""Figure 4: real geometric projections, CPC reconstruction and state decoding."""

import os  # Public release: configurable data roots.
from pathlib import Path
import argparse
import csv
import json
import shutil
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection, QuadMesh
from matplotlib.colors import Normalize, LogNorm, ListedColormap
from matplotlib.cm import ScalarMappable
from matplotlib.patches import FancyArrowPatch

DEFAULT_SOURCE = (
    Path(os.environ["HCP_SOURCE_PACKAGE"]) if os.environ.get("HCP_SOURCE_PACKAGE") else None
)
ROOT = Path(__file__).resolve().parents[1]
BLUE, DARK, GREY = "#286B8B", "#203444", "#788690"
BAND_LABELS = ["1 (constant)", "2-10", "11-50", "51-200", "Uncaptured"]
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 7,
        "axes.titlesize": 8,
        "axes.labelsize": 7,
        "xtick.labelsize": 6,
        "ytick.labelsize": 6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.65,
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "text.usetex": False,
        "savefig.facecolor": "white",
    }
)


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def prepare_inputs(root, source):
    data = root / "source_data"
    data.mkdir(exist_ok=True, parents=True)
    entries = [
        ("figure_data/surfaces_and_eigenmodes.npz", "surfaces_and_eigenmodes.npz"),
        ("figure_data/cpca_basis_REST1_LR.npz", "cpca_basis_REST1_LR.npz"),
    ]
    inputs = [
        (source / relative if source else data / name, data / name) for relative, name in entries
    ]
    for original, _ in inputs:
        if not original.is_file():
            raise FileNotFoundError(f"Missing figure input: {original}")
    for original, local in inputs:
        if original.resolve() != local.resolve():
            shutil.copy2(original, local)
    return data


def cortical_map(ax, surface, hemi, values=None):
    """Reuse the existing lateral-view, depth-sorted triangle rendering convention."""
    side = -1 if hemi == "L" else 1
    vertices = surface[hemi + ("_pial_vertices" if values is None else "_inflated_vertices")]
    faces = surface[hemi + "_faces"]
    xy = np.c_[side * vertices[:, 1], vertices[:, 2]]
    order = np.argsort(side * vertices[faces, 0].mean(axis=1))
    if values is None:
        triangles = vertices[faces]
        normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-15)
        light = np.array([side * 0.8, -0.25, 0.55])
        light /= np.linalg.norm(light)
        intensity = 0.53 + 0.40 * np.maximum(normals @ light, 0)
        colors = np.c_[intensity, intensity, intensity, np.ones(len(faces))]
        collection = PolyCollection(
            xy[faces][order],
            facecolors=colors[order],
            edgecolors="#83909A",
            linewidths=0.065,
            antialiaseds=False,
            rasterized=False,
        )
        collection.set_gid("cortical_surface_mesh")
    else:
        full = np.full(len(vertices), np.nan)
        full[surface[hemi + "_indices"]] = values
        triangle_values = full[faces]
        valid = np.isfinite(triangle_values).all(axis=1)
        means = np.zeros(len(faces))
        means[valid] = triangle_values[valid].mean(axis=1)
        colors = plt.get_cmap("RdBu_r")(Normalize(-1, 1)(means))
        colors[~valid] = [0.84, 0.85, 0.86, 1]
        collection = PolyCollection(
            xy[faces][order],
            facecolors=colors[order],
            edgecolors="face",
            linewidths=0.35,
            antialiaseds=False,
            rasterized=False,
        )
    ax.add_collection(collection)
    ax.set(
        xlim=(xy[:, 0].min() - 2, xy[:, 0].max() + 2), ylim=(xy[:, 1].min() - 2, xy[:, 1].max() + 2)
    )
    ax.set_aspect("equal")
    ax.axis("off")


def retain_vectors(fig):
    fig.canvas.draw()
    for ax in fig.axes:
        for collection in ax.collections:
            collection.set_rasterized(False)
            if (
                isinstance(collection, (PolyCollection, QuadMesh))
                and collection.get_gid() != "cortical_surface_mesh"
            ):
                collection.set_edgecolor("face")
                collection.set_linewidth(0.35)
                collection.set_antialiased(False)


def main(root, source):
    validation_path = root / "source_data/consensus_validation.json"
    if not validation_path.is_file():
        raise ValueError(
            "Figure 4 requires single-frame consensus_validation.json; regenerate its inputs."
        )
    decoding_validation = json.loads(validation_path.read_text())
    if (
        decoding_validation.get("window_frames") != 1
        or decoding_validation.get("window_lags") != [0]
        or decoding_validation.get("selection_rule") != "all_mse"
        or decoding_validation.get("feature_type") != "real_geometric"
        or decoding_validation.get("imaginary_features") != 0
    ):
        raise ValueError("Figure 4 requires real-only, one-frame decoding selected by all_mse.")
    data = prepare_inputs(root, source)
    surface = np.load(data / "surfaces_and_eigenmodes.npz")
    basis = np.load(data / "cpca_basis_REST1_LR.npz")
    increment = np.load(data / "geometry_incremental_energy_real.npz")["vertex"][:, :30]
    cumulative = increment.cumsum(axis=0)
    mean = cumulative.mean(axis=1)
    assert increment.shape == (200, 30) and np.all(increment >= 0)
    assert np.all(cumulative <= 1 + 1e-7)
    # Verify real phase-snapshot energy by separately projecting the two real maps.
    # This spatial operation does not apply a temporal Hilbert transform.
    psi = basis["complex_vectors"][:, :30].conj().astype(np.complex128)
    direct = np.zeros_like(increment)
    grams, qr_errors, offset = {}, {}, 0
    for hemi in ["L", "R"]:
        E = surface[hemi + "_eigenmodes"]
        assert E.shape[1] == 200
        Q, _ = np.linalg.qr(E, mode="reduced")
        real_coeff = Q.T @ psi[offset : offset + len(E)].real
        imaginary_coeff = Q.T @ psi[offset : offset + len(E)].imag
        direct += real_coeff**2 + imaginary_coeff**2
        G = E.T @ E
        norm = G / np.sqrt(np.outer(np.diag(G), np.diag(G)))
        grams[hemi] = float(abs(norm - np.eye(200)).max())
        qr_errors[hemi] = float(abs(Q.T @ Q - np.eye(200)).max())
        offset += len(E)
    assert offset == len(psi) == 4801
    direct /= np.sum(abs(psi) ** 2, axis=0)
    projection_error = float(abs(direct.cumsum(axis=0) - cumulative).max())
    assert projection_error < 5e-5, projection_error

    bands = np.vstack(
        [
            increment[0],
            increment[1:10].sum(axis=0),
            increment[10:50].sum(axis=0),
            increment[50:200].sum(axis=0),
            1 - cumulative[-1],
        ]
    )
    assert np.all(bands >= 0) and np.allclose(bands.sum(axis=0), 1, atol=1e-12)
    write_csv(
        data / "geometric_order_contributions.csv",
        [
            dict(CPC=k + 1, **{label: float(bands[j, k]) for j, label in enumerate(BAND_LABELS)})
            for k in range(30)
        ],
    )
    write_csv(
        data / "cumulative_spatial_energy.csv",
        [
            dict(
                modes_per_hemisphere=m,
                **{f"CPC{k + 1}": float(cumulative[m - 1, k]) for k in range(30)},
                equal_mean=float(mean[m - 1]),
            )
            for m in range(1, 201)
        ],
    )
    write_csv(
        data / "individual_geometric_mode_contributions.csv",
        [
            dict(
                geometric_order=m,
                **{f"CPC{k + 1}": float(increment[m - 1, k]) for k in range(30)},
                equal_mean=float(increment[m - 1].mean()),
            )
            for m in range(1, 201)
        ],
    )
    write_csv(
        data / "cpc_spatial_coverage_summary.csv",
        [
            dict(
                modes_per_hemisphere=m,
                total_geometric_coefficients=2 * m,
                cortical_vertices=4801,
                spatial_dimension_fraction=2 * m / 4801,
                equal_mean_spatial_energy=float(mean[m - 1]),
            )
            for m in [10, 50, 200]
        ],
    )

    cpc_curve = data / "cpca_real_activity_extended.csv"
    if not cpc_curve.is_file():
        cpc_curve = data / "cpca_real_activity.csv"
    with cpc_curve.open() as f:
        cpc_activity_rows = list(csv.DictReader(f))
    with (data / "geometry_real_activity.csv").open() as f:
        geo_activity_rows = list(csv.DictReader(f))
    cortical_activity = np.array([float(row["residual_r2"]) for row in cpc_activity_rows])
    geometry_cortical = np.array([float(row["residual_r2"]) for row in geo_activity_rows])
    cpc_counts = np.array([int(row["CPCs"]) for row in cpc_activity_rows])
    geo_mode_counts = np.array([2 * int(row["modes_per_hemisphere"]) for row in geo_activity_rows])
    assert np.array_equal(cpc_counts, np.arange(1, len(cpc_counts) + 1))
    assert np.array_equal(geo_mode_counts, 2 * np.arange(1, 201))
    assert np.isfinite(cortical_activity).all() and np.isfinite(geometry_cortical).all()
    with (data / "direct_decoding_summary.csv").open() as f:
        decoding = {row["condition"]: row for row in csv.DictReader(f)}
    assert list(decoding) == ["geo15", "geo50", "geo100", "geo150", "geo200"]
    assert decoding_validation["status"] == "PASS"
    assert decoding_validation["reconstructed_consensus_matches_saved"]
    # Close the space left by the removed schematic, preserving panel dimensions.
    fig = plt.figure(figsize=(7.4, 8.28))

    # a: cortical surfaces and representative geometric eigenmodes.
    fig.text(
        0.07,
        0.911957,
        "a  A spatial basis defined by cortical geometry",
        fontsize=8.8,
        fontweight="bold",
        color=DARK,
    )
    orders = [1, 2, 3, 4, 5, 6, 10, 20, 50, 100, 150, 200]
    grid = fig.add_gridspec(
        3, 4, left=0.265, right=0.95, bottom=0.618478, top=0.878261, hspace=0.36, wspace=0.15
    )
    fig.text(0.085, 0.864130, "Cortical surface", fontsize=6.8, color=DARK)
    for hemi, y in [("L", 0.735870), ("R", 0.619565)]:
        ax = fig.add_axes([0.080, y, 0.14, 0.115217])
        cortical_map(ax, surface, hemi)
        ax.text(
            -0.05,
            0.5,
            "Left" if hemi == "L" else "Right",
            transform=ax.transAxes,
            rotation=90,
            ha="center",
            va="center",
            fontsize=6,
            color=GREY,
        )
    for position, order in enumerate(orders):
        pair = grid[position // 4, position % 4].subgridspec(1, 2, wspace=0.01)
        bounds = grid[position // 4, position % 4].get_position(fig)
        fig.text(
            (bounds.x0 + bounds.x1) / 2,
            bounds.y1 + 0.002174,
            f"Mode {order}",
            ha="center",
            fontsize=6.5,
            color=DARK,
        )
        for j, hemi in enumerate(["L", "R"]):
            values = surface[hemi + "_eigenmodes"][:, order - 1].copy()
            values *= np.sign(values[np.argmax(abs(values))])
            values /= abs(values).max()
            cortical_map(fig.add_subplot(pair[0, j]), surface, hemi, values)
    arrow = FancyArrowPatch(
        (0.221, 0.751087),
        (0.250, 0.751087),
        transform=fig.transFigure,
        arrowstyle="-|>",
        mutation_scale=8,
        lw=0.8,
        color=GREY,
    )
    fig.add_artist(arrow)
    cb = fig.colorbar(
        ScalarMappable(norm=Normalize(-1, 1), cmap="RdBu_r"),
        cax=fig.add_axes([0.495, 0.585870, 0.24, 0.008696]),
        orientation="horizontal",
        ticks=[-1, 0, 1],
    )
    cb.ax.tick_params(labelsize=5.5, length=1.8, pad=1)
    cb.set_label("Normalized geometric mode value", fontsize=6, labelpad=2)
    # b: individual geometric contributions to each CPC.
    fig.text(
        0.07,
        0.535870,
        "b  Geometric contributions",
        fontsize=8.8,
        fontweight="bold",
        color=DARK,
    )
    ax = fig.add_axes([0.095, 0.350870, 0.370, 0.157826])
    mesh = ax.pcolormesh(
        np.arange(201) + 0.5,
        np.arange(31) + 0.5,
        100 * increment.T,
        cmap="magma",
        norm=LogNorm(vmin=0.0001, vmax=100),
        rasterized=False,
        shading="flat",
    )
    mesh.set_gid("mode_contribution_matrix")
    assert np.array_equal(np.asarray(mesh.get_array()), 100 * increment.T)
    ax.set(
        xlim=(0.5, 200.5),
        ylim=(30.5, 0.5),
        xticks=[1, 50, 100, 150, 200],
        yticks=[1, 5, 10, 15, 20, 25, 30],
        xlabel="Geometric mode order (per hemisphere)",
        ylabel="CPC",
    )
    ax.tick_params(length=2)
    cb = fig.colorbar(
        mesh, cax=fig.add_axes([0.486, 0.350870, 0.010, 0.157826]), ticks=[0.0001, 0.01, 1, 100]
    )
    cb.ax.set_yticklabels(["0.0001", "0.01", "1", "100"])
    cb.ax.tick_params(labelsize=5.5, length=2)
    cb.minorticks_off()
    cb.set_label("Spatial energy contribution (%)", fontsize=6, labelpad=4)

    # c: use the same denominator as the heatmap: each CPC's full spatial energy.
    # Each abscissa includes this many geometric modes in each hemisphere.
    fig.text(
        0.635,
        0.535870,
        "c  Cumulative CPC reconstruction",
        fontsize=8.8,
        fontweight="bold",
        color=DARK,
    )
    ax = fig.add_axes([0.690, 0.350870, 0.260, 0.157826])
    cpc_colors = plt.get_cmap("viridis")(np.linspace(0.05, 0.88, 30))
    cpc_cmap = ListedColormap(cpc_colors)
    mode_counts = np.arange(201)
    captured = 100 * np.vstack([np.zeros((1, 30)), cumulative])
    for k, color in enumerate(cpc_colors):
        (curve,) = ax.plot(mode_counts, captured[:, k], color=color, lw=0.65, alpha=0.9)
        curve.set_gid(f"CPC{k + 1}_cumulative_spatial_energy")
    ax.plot(
        mode_counts,
        captured.mean(axis=1),
        color="#141414",
        ls="--",
        lw=1.3,
        label="CPC1-30 mean",
        zorder=5,
    )
    ax.set(
        xlim=(0, 200),
        ylim=(0, 102),
        xticks=[0, 50, 100, 150, 200],
        yticks=[0, 25, 50, 75, 100],
        xlabel="Geometric modes per hemisphere",
        ylabel="Spatial energy captured (%)",
    )
    ax.tick_params(length=2)
    ax.legend(
        loc="center right",
        bbox_to_anchor=(1.03, 0.45),
        fontsize=5.4,
        frameon=False,
        handlelength=2.3,
        handletextpad=0.5,
    )
    cb = fig.colorbar(
        ScalarMappable(norm=Normalize(1, 30), cmap=cpc_cmap),
        cax=ax.inset_axes([0.55, 0.12, 0.40, 0.045]),
        orientation="horizontal",
        ticks=[1, 10, 20, 30],
    )
    cb.ax.set_title("CPC", fontsize=5.8, pad=2)
    cb.ax.tick_params(labelsize=5, length=1.5, pad=1)

    # d: same activity target and variance denominator for both representations.
    fig.text(
        0.07, 0.288043, "d  Activity variance retained", fontsize=8.8, fontweight="bold", color=DARK
    )
    ax = fig.add_axes([0.095, 0.096739, 0.374, 0.164130])
    orange = "#B57036"
    ax.plot(cpc_counts, 100 * cortical_activity, color=BLUE, lw=1.8, label="CPCs", zorder=4)
    ax.plot(
        geo_mode_counts,
        100 * geometry_cortical,
        color=orange,
        lw=1.5,
        label="Geometric modes",
    )
    # Count each CPC once; geometric modes are counted across both hemispheres.
    # Both curves reconstruct the same observed real BOLD field.
    target = 100 * cortical_activity[29]
    matched = np.flatnonzero(100 * geometry_cortical >= target)
    if not len(matched):
        raise ValueError("The geometric curve does not reach the CPC30 level")
    match_index = int(matched[0])
    match_count = int(geo_mode_counts[match_index])
    ax.plot([30, match_count], [target, target], ls="--", lw=0.8, color=GREY, zorder=2)
    ax.scatter([30], [target], s=18, color=BLUE, zorder=5)
    ax.scatter(
        [match_count, geo_mode_counts[-1]],
        100 * geometry_cortical[[match_index, -1]],
        s=18,
        color=orange,
        zorder=5,
    )
    ax.annotate(
        f"30 CPCs: {target:.1f}%",
        (30, target),
        xytext=(2, 17),
        textcoords="offset points",
        fontsize=6.2,
        color=BLUE,
        arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.6),
    )
    ax.annotate(
        f"{match_count} geometric\nmodes",
        (match_count, target),
        xytext=(6, -24),
        textcoords="offset points",
        fontsize=5.9,
        color=orange,
        arrowprops=dict(arrowstyle="-", color=orange, lw=0.6),
    )
    ax.annotate(
        f"{100 * geometry_cortical[-1]:.1f}%",
        (geo_mode_counts[-1], 100 * geometry_cortical[-1]),
        xytext=(-5, -17),
        textcoords="offset points",
        fontsize=6.1,
        color=orange,
        ha="right",
    )
    ax.set(
        xlim=(0, 407),
        ylim=(0, 100),
        xticks=[0, 100, 200, 300, 400],
        yticks=[0, 25, 50, 75, 100],
        ylabel="Cortical activity variance (%)",
        xlabel="Number of components",
    )
    ax.tick_params(length=2)
    ax.legend(fontsize=5.4, frameon=False, loc="upper right")

    # e: geometric decoders scored on the same six-HMM unanimous REST2 frames.
    fig.text(
        0.545, 0.288043, "e  Network-state decoding", fontsize=8.8, fontweight="bold", color=DARK
    )
    ax = fig.add_axes([0.595, 0.096739, 0.355, 0.164130])
    geo_rows = list(decoding.values())
    ax.errorbar(
        [2 * int(row["modes_per_hemisphere"]) for row in geo_rows],
        [100 * float(row["accuracy_mean"]) for row in geo_rows],
        yerr=[100 * float(row["accuracy_sd"]) for row in geo_rows],
        fmt="o-",
        color=orange,
        lw=1.3,
        ms=3.7,
        capsize=2.5,
        elinewidth=0.8,
        label="Geometric modes",
    )
    for row in geo_rows:
        count = 2 * int(row["modes_per_hemisphere"])
        ax.annotate(
            f"{100 * float(row['accuracy_mean']):.1f}%",
            (count, 100 * (float(row["accuracy_mean"]) + float(row["accuracy_sd"]))),
            xytext=(3 if count == 30 else -3 if count == 400 else 0, 5),
            textcoords="offset points",
            ha="left" if count == 30 else "right" if count == 400 else "center",
            fontsize=6.1,
            color=orange,
        )
    ax.set(
        xlim=(0, 420),
        ylim=(0, 100),
        xticks=[30, 100, 200, 300, 400],
        yticks=[40, 50, 60, 70, 80, 90],
        ylabel="State decoding accuracy (%)",
        xlabel="Geometric modes (both hemispheres)",
    )
    ax.tick_params(length=2)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], fontsize=5.4, frameon=False, loc="lower right")

    retain_vectors(fig)
    for ext in ["pdf", "svg", "png"]:
        fig.savefig(
            root / f"Figure_4_geometric_basis.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.08
        )
    # Inspect text boxes to catch cropped labels before PDF review.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    out_of_bounds = []
    for text in fig.findobj(match=matplotlib.text.Text):
        if text.get_visible() and text.get_text().strip():
            box = text.get_window_extent(renderer=renderer)
            if (
                box.x0 < -1
                or box.y0 < -1
                or box.x1 > fig.bbox.width + 1
                or box.y1 > fig.bbox.height + 1
            ):
                out_of_bounds.append(text.get_text())
    assert not out_of_bounds, out_of_bounds
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    args = parser.parse_args()
    main(args.root, args.source)
