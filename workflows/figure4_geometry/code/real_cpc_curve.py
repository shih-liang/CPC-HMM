"""Recover real BOLD reconstruction curves from saved training covariances.

The analytic and real covariances must use the same observations, centering and
denominator. This reads existing CPCA training statistics; it does not fit an HMM
or apply a Hilbert transform to geometric features.
"""

import argparse
import csv
import json
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.environ.setdefault("OMP_NUM_THREADS", "8")
import numpy as np
from scipy.linalg import eigh


def main(data, out, count):
    covariance = np.load(data / "extended_training_complex_covariance.npy").astype(np.complex128)
    real_covariance = np.load(data / "extended_training_real_covariance.npy").astype(float)
    if covariance.shape != real_covariance.shape or not 1 <= count <= len(covariance):
        raise ValueError("Covariance shapes or requested component count are invalid")
    values, vectors = eigh(
        covariance, subset_by_index=(len(covariance) - count, len(covariance) - 1)
    )
    values, vectors = values[::-1], vectors[:, ::-1]
    # For FFT analytic signals, Z.T@Z = 2*X.T@X - Re(Z.conj().T@Z).
    # This retains the real DC/Nyquist terms rather than assuming proper signals.
    pseudo_covariance = 2 * real_covariance - covariance.real
    gram = vectors.T @ vectors
    projected_pseudo = vectors.T @ pseudo_covariance @ vectors
    pseudo_energy = (gram.conj() * projected_pseudo).cumsum(0).cumsum(1).diagonal().real
    pseudo_cross = np.sum(vectors.conj() * (pseudo_covariance @ vectors), axis=0).real.cumsum()
    total = np.trace(real_covariance)
    energy = (values.cumsum() + pseudo_energy) / (2 * total)
    r2 = (values.cumsum() + 2 * pseudo_cross - pseudo_energy) / (2 * total)
    if not np.isfinite(r2).all() or np.any(r2 > 1 + 1e-5):
        raise ValueError("Invalid reconstruction fractions")
    # Independently computed real time-domain residuals provide a replay check.
    with (out / "cpca_real_activity.csv").open() as handle:
        reference = list(csv.DictReader(handle))
    overlap = min(count, len(reference))
    error = float(
        np.max(np.abs(r2[:overlap] - [float(r["residual_r2"]) for r in reference[:overlap]]))
    )
    if error > 1e-5:
        raise ValueError(f"Saved covariance and direct reconstruction disagree: {error}")
    with (out / "cpca_real_activity_extended.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "CPCs",
                "real_coordinate_count",
                "reconstruction_energy_fraction",
                "residual_r2",
                "residual_energy_fraction",
            ],
        )
        writer.writeheader()
        writer.writerows(
            dict(
                CPCs=k + 1,
                real_coordinate_count=2 * (k + 1),
                reconstruction_energy_fraction=float(energy[k]),
                residual_r2=float(r2[k]),
                residual_energy_fraction=float(1 - r2[k]),
            )
            for k in range(count)
        )
    np.savez_compressed(
        out / "real_cpc_curve_statistics.npz",
        eigenvalues=values,
        pseudo_energy=pseudo_energy,
        pseudo_cross=pseudo_cross,
        real_bold_variance=total,
    )
    checks = dict(
        components=count,
        reference_components=overlap,
        max_absolute_difference_from_direct_real_reconstruction=error,
        real_bold_r2={str(k): float(r2[k - 1]) for k in (30, 200, 400) if k <= count},
        status="PASS",
    )
    (out / "real_cpc_curve_check.json").write_text(json.dumps(checks, indent=2) + "\n")
    print(json.dumps(checks), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--components", type=int, default=400)
    args = parser.parse_args()
    main(args.data, args.out, args.components)
