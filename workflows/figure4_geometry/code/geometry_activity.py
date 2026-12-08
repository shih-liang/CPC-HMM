#!/usr/bin/env python3
"""Real geometric projection of CPC spatial snapshots and observed cortical BOLD.

No analytic signal is constructed here. Existing CPC coefficients remain complex;
their real reconstruction is Re(C U^H) = Re(C) Re(U)^T + Im(C) Im(U)^T.
All geometric projections act on real spatial maps or real cortical activity.
"""

import argparse
import csv
import json
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
import numpy as np


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def geometry_basis(surface):
    q = np.zeros((4801, 400), dtype=np.float64)
    offset, errors = 0, {}
    for side, hemi in enumerate(("L", "R")):
        eigenmodes = surface[hemi + "_eigenmodes"]
        if np.iscomplexobj(eigenmodes):
            raise ValueError("Geometric eigenmodes must be real")
        local, _ = np.linalg.qr(eigenmodes.astype(np.float64), mode="reduced")
        q[offset : offset + len(local), side * 200 : (side + 1) * 200] = local
        errors[hemi] = float(abs(local.T @ local - np.eye(200)).max())
        offset += len(local)
    assert offset == 4801 and max(errors.values()) < 1e-10
    return q, errors


def spatial_outputs(u, q, out):
    # The displayed spatial mode is psi=conj(U), because the pipeline stores C=Z@U.
    real_map, imag_map = u[:, :30].real.astype(float), -u[:, :30].imag.astype(float)
    projected_real, projected_imag = q.T @ real_map, q.T @ imag_map
    real_energy = np.square(real_map).sum(axis=0)
    imag_energy = np.square(imag_map).sum(axis=0)
    real_added = np.square(projected_real).reshape(2, 200, 30).sum(axis=0)
    imag_added = np.square(projected_imag).reshape(2, 200, 30).sum(axis=0)
    increment = (real_added + imag_added) / (real_energy + imag_energy)
    separate_real = real_added / real_energy
    separate_imag = np.divide(
        imag_added, imag_energy, out=np.zeros_like(imag_added), where=imag_energy > 1e-20
    )
    phase_energy = np.zeros(30)
    phase_added = np.zeros((200, 30))
    phases = np.arange(64) * (2 * np.pi / 64)
    for phase in phases:
        snapshot = real_map * np.cos(phase) - imag_map * np.sin(phase)
        projected = q.T @ snapshot
        phase_energy += np.square(snapshot).sum(axis=0) / len(phases)
        phase_added += np.square(projected).reshape(2, 200, 30).sum(axis=0) / len(phases)
    explicit = phase_added / phase_energy
    error = float(abs(explicit - increment).max())
    assert error < 1e-12
    cumulative = increment.cumsum(axis=0)
    assert np.all(increment >= 0) and np.all(cumulative <= 1 + 1e-10)
    np.savez_compressed(
        out / "geometry_incremental_energy_real.npz",
        vertex=explicit,
        phase_average_increment=explicit,
        phase_average_cumulative=explicit.cumsum(axis=0),
        real_map_fraction=separate_real,
        imag_map_fraction=separate_imag,
        real_map_cumulative=separate_real.cumsum(axis=0),
        imag_map_cumulative=separate_imag.cumsum(axis=0),
        real_map_total_energy=real_energy,
        imag_map_total_energy=imag_energy,
        phase_average_total_energy=phase_energy,
        phases=phases,
    )
    write_csv(
        out / "cumulative_spatial_energy_real.csv",
        [
            dict(
                modes_per_hemisphere=m + 1,
                **{f"CPC{k + 1}": float(cumulative[m, k]) for k in range(30)},
                equal_mean=float(cumulative[m].mean()),
            )
            for m in range(200)
        ],
    )
    write_csv(
        out / "individual_geometric_mode_contributions_real.csv",
        [
            dict(
                geometric_order=m + 1,
                **{f"CPC{k + 1}": float(increment[m, k]) for k in range(30)},
                equal_mean=float(increment[m].mean()),
            )
            for m in range(200)
        ],
    )
    write_csv(
        out / "separate_real_imag_spatial_energy.csv",
        [
            dict(
                CPC=k + 1,
                modes_per_hemisphere=m + 1,
                real_map_captured_fraction=float(separate_real[: m + 1, k].sum()),
                imaginary_map_captured_fraction=float(separate_imag[: m + 1, k].sum()),
                phase_average_captured_fraction=float(cumulative[m, k]),
                real_map_total_energy=float(real_energy[k]),
                imaginary_map_total_energy=float(imag_energy[k]),
            )
            for k in range(30)
            for m in range(200)
        ],
    )
    return dict(
        definition="Ratio of phase-averaged projected energy to phase-averaged total energy of real snapshots",
        snapshots="Re(psi)*cos(alpha) - Im(psi)*sin(alpha), psi=conj(U)",
        equally_spaced_phases=len(phases),
        explicit_phase_vs_real_imag_energy_max_error=error,
        spatial_complex_coefficients_used=False,
        imaginary_CPC_spatial_maps_retained=True,
        mean_captured_energy={str(m): float(cumulative[m - 1].mean()) for m in (10, 50, 200)},
    )


def prefix_energy(second_moment, gram):
    return (second_moment * gram).cumsum(axis=0).cumsum(axis=1).diagonal()[1::2]


def summarize_activity(stats, out):
    total = float(stats["real_bold_total_energy"])
    h = stats["coefficient_second_moment"]
    cross = stats["coefficient_cortical_cross"].cumsum()[1::2]
    energy = prefix_energy(h, stats["spatial_gram"])
    r2 = (2 * cross - energy) / total
    geometric_energy = stats["geometry_coordinate_energy"].reshape(2, 200).sum(axis=0).cumsum()
    geometric_total = geometric_energy[-1]
    geometry_overlap = stats["maps_geometry_overlap"]
    geo_cross = (stats["coefficient_geometry_cross"] * geometry_overlap).sum(axis=1).cumsum()[1::2]
    geo_predicted = prefix_energy(h, stats["projected_spatial_gram"])
    geo_r2 = (2 * geo_cross - geo_predicted) / geometric_total
    write_csv(
        out / "cpca_real_activity.csv",
        [
            dict(
                CPCs=k + 1,
                real_coordinate_count=2 * (k + 1),
                reconstruction_energy_fraction=float(energy[k] / total),
                residual_r2=float(r2[k]),
                residual_energy_fraction=float(1 - r2[k]),
            )
            for k in range(200)
        ],
    )
    write_csv(
        out / "geometry_real_activity.csv",
        [
            dict(
                modes_per_hemisphere=m + 1,
                real_coordinate_count=2 * (m + 1),
                reconstruction_energy_fraction=float(geometric_energy[m] / total),
                residual_r2=float(geometric_energy[m] / total),
                residual_energy_fraction=float(1 - geometric_energy[m] / total),
            )
            for m in range(200)
        ],
    )
    write_csv(
        out / "geometry_real_activity_retention.csv",
        [
            dict(
                CPCs=k + 1,
                real_coordinate_count=2 * (k + 1),
                geometry_activity_reconstruction_energy_fraction=float(
                    geo_predicted[k] / geometric_total
                ),
                geometry_activity_residual_r2=float(geo_r2[k]),
                geometry_activity_residual_energy_fraction=float(1 - geo_r2[k]),
                cortical_reconstruction_energy_fraction=float(energy[k] / total),
                cortical_residual_r2=float(r2[k]),
            )
            for k in range(200)
        ],
    )
    matches = np.flatnonzero(geometric_energy / total >= r2[29])
    assert total > 0 and np.all(geometric_energy >= 0) and geometric_total <= total * (1 + 1e-9)
    return dict(
        denominator="Sum of squared demeaned REAL cortical BOLD across 1003 REST1_LR scans, all 1200 frames and 4801 vertices",
        cortical_real_energy=total,
        cpc_reconstruction="Re(C_K U_K^H), using saved complex CPC coefficients and their matching extended basis",
        cpc_residual_r2="1 - sum((X_real - Re(C_K U_K^H))^2)/sum(X_real^2)",
        geometric_reconstruction="X_real Q_M Q_M^T; Q_M includes M real QR modes per hemisphere",
        geometry_target="X_real Q_200; CPC prediction is Re(C_K U_K^H) Q_200",
        selected_CPCs={
            str(k): dict(
                real_coordinates=2 * k,
                energy_fraction=float(energy[k - 1] / total),
                residual_r2=float(r2[k - 1]),
                geometry_target_residual_r2=float(geo_r2[k - 1]),
            )
            for k in (3, 10, 30, 50, 100, 200)
        },
        selected_geometric_dimensions={
            str(2 * m): float(geometric_energy[m - 1] / total) for m in (10, 15, 50, 100, 150, 200)
        },
        geometric_real_coordinates_matching_CPC30_r2=int(2 * (matches[0] + 1))
        if len(matches)
        else None,
        CPC_energy_fraction_vs_residual_r2_max_difference=float(abs(energy / total - r2).max()),
    )


def self_check():
    rng = np.random.default_rng(671)
    x = rng.normal(size=(23, 19))
    c = rng.normal(size=(23, 7)) + 1j * rng.normal(size=(23, 7))
    u = rng.normal(size=(19, 7)) + 1j * rng.normal(size=(19, 7))
    q, _ = np.linalg.qr(rng.normal(size=(19, 8)))
    f = np.stack((c.real, c.imag), axis=-1).reshape(23, 14)
    a = np.stack((u.real, u.imag), axis=-1).reshape(19, 14)
    np.testing.assert_allclose(f @ a.T, (c @ u.conj().T).real, atol=1e-12)
    energy = prefix_energy(f.T @ f, a.T @ a)
    cross = (f * (x @ a)).sum(axis=0).cumsum()[1::2]
    for k in (1, 3, 7):
        prediction = f[:, : 2 * k] @ a[:, : 2 * k].T
        np.testing.assert_allclose(energy[k - 1], np.square(prediction).sum(), rtol=1e-12)
        np.testing.assert_allclose(
            np.square(x).sum() - 2 * cross[k - 1] + energy[k - 1],
            np.square(x - prediction).sum(),
            rtol=1e-12,
        )
        y = x @ q
        prediction = prediction @ q
        aq = a[:, : 2 * k].T @ q
        predicted_energy = ((f[:, : 2 * k].T @ f[:, : 2 * k]) * (aq @ aq.T)).sum()
        xy = ((f[:, : 2 * k].T @ y) * aq).sum()
        np.testing.assert_allclose(
            np.square(y).sum() - 2 * xy + predicted_energy,
            np.square(y - prediction).sum(),
            rtol=1e-12,
        )
    print(
        "SELF CHECK PASSED: map convention and real cortical/geometry residual identities",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=Path(os.environ.get("HCP_DERIVATIVES", "/configure/HCP_DERIVATIVES"))
        / "wave_rsn_revision_20260906/data",
    )
    parser.add_argument(
        "--raw",
        type=Path,
        default=Path(os.environ.get("HCP_CORTICAL_ROOT", "/configure/HCP_CORTICAL_ROOT"))
        / "input_hmm_order/group_fs4_concat_z_hmm_order.npy",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default=os.environ.get("HCP_DEVICE", "cuda:0"))
    parser.add_argument(
        "--stats",
        type=Path,
        help="Regenerate the three real-activity CSVs from saved sufficient statistics; no torch or source arrays needed",
    )
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    self_check()
    if args.self_check:
        return
    if args.stats:
        args.output.mkdir(parents=True, exist_ok=True)
        with np.load(args.stats) as stats:
            activity = summarize_activity(stats, args.output)
        write_json(
            args.output / "real_activity_summary.json",
            dict(complete=True, sufficient_statistics=str(args.stats), activity=activity),
        )
        print("REAL ACTIVITY CSVs REGENERATED", json.dumps(activity), flush=True)
        return
    import torch

    torch.set_num_threads(8)
    if torch.device(args.device).type == "cuda":
        torch.cuda.set_device(args.device)
    torch.set_float32_matmul_precision("highest")
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "real_geometry_summary.json").exists():
        raise FileExistsError("Refusing to overwrite completed real geometry analysis")
    started = time.monotonic()
    surface = np.load(args.source / "surfaces_and_eigenmodes.npz")
    original = np.load(args.source / "training_bases.npz")
    extended = np.load(args.source / "extended_training_bases.npz")
    indices = extended["vertex_indices"]
    expected = np.r_[surface["L_indices"], len(surface["L_pial_vertices"]) + surface["R_indices"]]
    assert np.array_equal(indices, expected) and np.array_equal(indices, original["vertex_indices"])
    assert np.array_equal(extended["training_scans"], np.arange(1003) * 4)
    q, qr_error = geometry_basis(surface)
    spatial = spatial_outputs(original["complex_vectors"], q, args.output)
    u = extended["complex_vectors"].astype(np.complex128)
    assert u.shape == (4801, 200)
    maps = np.stack((u.real, u.imag), axis=-1).reshape(4801, 400)
    overlap = maps.T @ q
    projections = torch.as_tensor(np.c_[maps, q], device=args.device, dtype=torch.float64)
    raw = np.load(args.raw, mmap_mode="r").reshape(4012, 1200, 5124)
    coefficients = np.load(args.source / "cpca_scores_200.npy", mmap_mode="r")
    assert coefficients.shape == (4012, 1200, 200)
    ff = torch.zeros((400, 400), device=args.device, dtype=torch.float64)
    fy = torch.zeros_like(ff)
    cortical_cross = torch.zeros(400, device=args.device, dtype=torch.float64)
    geometry_energy = torch.zeros_like(cortical_cross)
    total = torch.zeros((), device=args.device, dtype=torch.float64)
    residual_mean_max = 0.0
    train = np.arange(1003) * 4
    sample_checks = []
    for first in range(0, len(train), 8):
        scans = train[first : first + 8]
        x = np.asarray(raw[scans][:, :, indices], dtype=np.float64)
        residual_mean_max = max(residual_mean_max, float(abs(x.mean(axis=1)).max()))
        x -= x.mean(axis=1, keepdims=True)
        c = np.asarray(coefficients[scans], dtype=np.complex128)
        f = np.stack((c.real, c.imag), axis=-1).reshape(-1, 400)
        xt = torch.as_tensor(x.reshape(-1, 4801), device=args.device)
        ft = torch.as_tensor(f, device=args.device)
        projected = xt @ projections
        y = projected[:, 400:]
        ff.addmm_(ft.T, ft)
        fy.addmm_(ft.T, y)
        cortical_cross += (ft * projected[:, :400]).sum(axis=0)
        geometry_energy += y.square().sum(axis=0)
        total += xt.square().sum()
        if first == 0:
            # Independent, direct spatial reconstruction on actual frames checks all signs and residuals.
            sx, sf = x[0, :120], f[:120]
            sh, sa = sf.T @ sf, maps.T @ maps
            scross = (sf * (sx @ maps)).sum(axis=0).cumsum()[1::2]
            se = prefix_energy(sh, sa)
            for k in (1, 30, 200):
                predicted = sf[:, : 2 * k] @ maps[:, : 2 * k].T
                complex_prediction = (c[0, :120, :k] @ u[:, :k].conj().T).real
                convention_error = float(abs(predicted - complex_prediction).max())
                direct_error = float(np.square(sx - predicted).sum())
                formula_error = float(np.square(sx).sum() - 2 * scross[k - 1] + se[k - 1])
                assert convention_error < 1e-10
                assert abs(direct_error - formula_error) / direct_error < 1e-10
                sample_checks.append(
                    dict(
                        CPCs=k,
                        convention_max_error=convention_error,
                        direct_residual_energy=direct_error,
                        sufficient_statistic_residual_energy=formula_error,
                    )
                )
            for m in (15, 200):
                cols = np.r_[np.arange(m), 200 + np.arange(m)]
                qm = q[:, cols]
                direct = np.square(sx - sx @ qm @ qm.T).sum()
                quadratic = np.square(sx).sum() - np.square(sx @ qm).sum()
                assert abs(direct - quadratic) / direct < 1e-10
        if first % 80 == 0:
            print(
                "REAL SUFFICIENT STATS",
                min(first + 8, 1003),
                1003,
                round(time.monotonic() - started, 1),
                flush=True,
            )
    stats = dict(
        real_bold_total_energy=total.cpu().numpy(),
        coefficient_second_moment=ff.cpu().numpy(),
        coefficient_geometry_cross=fy.cpu().numpy(),
        coefficient_cortical_cross=cortical_cross.cpu().numpy(),
        geometry_coordinate_energy=geometry_energy.cpu().numpy(),
        spatial_gram=maps.T @ maps,
        projected_spatial_gram=overlap @ overlap.T,
        maps_geometry_overlap=overlap,
    )
    np.savez_compressed(args.output / "real_activity_sufficient_stats.npz", **stats)
    activity = summarize_activity(stats, args.output)
    summary = dict(
        complete=True,
        participants=1003,
        acquisition="REST1_LR",
        frames_per_scan=1200,
        cortical_vertices=4801,
        spatial=spatial,
        activity=activity,
        hemispheric_QR_orthogonality_error=qr_error,
        original_float_mean_removed_max=residual_mean_max,
        direct_reconstruction_checks=sample_checks,
        geometry_inputs="Real spatial snapshots or real cortical activity only; no Hilbert transform applied",
        CPC_inputs="Existing analytic CPC coefficients retained; paired real and imaginary spatial maps retained",
        numerical_dtype="float64 for projection, sufficient statistics and reconstruction errors",
        sources=dict(
            raw=str(args.raw),
            coefficients=str(args.source / "cpca_scores_200.npy"),
            activity_basis=str(args.source / "extended_training_bases.npz"),
            spatial_basis=str(args.source / "training_bases.npz"),
        ),
        seconds=time.monotonic() - started,
    )
    write_json(args.output / "real_geometry_summary.json", summary)
    print("COMPLETE", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
