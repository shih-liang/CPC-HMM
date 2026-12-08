"""Compare observed BOLD maps grouped by HMM and single-frame CPC labels.

The observations are identical; only the state assignments differ. Spatial
comparisons require both assignments to occur in a run/state. Neither correct
classification nor agreement between HMM initializations selects these frames.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.signal import hilbert


def mean_valid(a, axis=0):
    a = np.asarray(a)
    valid = np.isfinite(a)
    n = valid.sum(axis)
    return np.divide(
        np.where(valid, a, 0).sum(axis), n, out=np.full(np.shape(n), np.nan), where=n > 0
    )


def grouped_maps(x, labels, states=12):
    counts = np.bincount(labels, minlength=states)
    sums = np.zeros((states, x.shape[1]), dtype=float)
    np.add.at(sums, labels, x)
    return np.divide(
        sums, counts[:, None], out=np.full_like(sums, np.nan), where=counts[:, None] > 0
    ), counts


def spatial_metrics(observed, decoded):
    """Pearson r across vertices and R-squared with a zero-activity baseline."""
    h, c = observed - observed.mean(), decoded - decoded.mean()
    denominator = np.linalg.norm(h) * np.linalg.norm(c)
    energy = observed @ observed
    r = float(h @ c / denominator) if denominator > 0 else np.nan
    r2 = float(1 - np.sum((decoded - observed) ** 2) / energy) if energy > 0 else np.nan
    return r, r2


def write_rows(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(args):
    scores = np.load(args.scores, mmap_mode="r")
    alpha = np.load(args.posterior, mmap_mode="r")
    pred = np.load(args.predictions, mmap_mode="r")
    raw = np.load(args.bold, mmap_mode="r")
    with np.load(args.basis) as basis:
        u, idx = basis["complex_vectors"][:, :30], basis["vertex_indices"]
    if alpha.ndim != 3 or alpha.shape[1:] != (1200, 12) or len(alpha) == 0 or len(alpha) % 4:
        raise ValueError("HMM posteriors must have shape (4*N,1200,12).")
    participants = len(alpha) // 4
    if pred.shape != (participants * 2, 1000, 12):
        raise ValueError("Predictions must follow REST2_LR/RL and frames 100:1100.")
    if (
        scores.ndim != 3
        or scores.shape[:2] != alpha.shape[:2]
        or scores.shape[2] < 30
        or not np.iscomplexobj(scores)
    ):
        raise ValueError("CPC scores are not aligned with the HMM array.")
    if raw.ndim == 2 and raw.shape[0] == len(alpha) * 1200:
        raw = raw.reshape(len(alpha), 1200, raw.shape[-1])
    if raw.ndim != 3 or raw.shape[:2] != alpha.shape[:2]:
        raise ValueError("BOLD must follow the same participant/run/frame order.")
    if (
        u.shape != (len(idx), 30)
        or len(np.unique(idx)) != len(idx)
        or np.any(idx < 0)
        or np.any(idx >= raw.shape[-1])
    ):
        raise ValueError("Invalid cortical vertex mapping.")

    def observed_scan(scan):
        x = np.asarray(raw[scan][:, idx], dtype=float)
        if not np.isfinite(x).all():
            raise ValueError(f"Non-finite BOLD in scan {scan}.")
        # This is the same full-run centering used by the CPC projection.
        return x - x.mean(0)

    calculated = hilbert(observed_scan(2), axis=0) @ u
    reference = np.asarray(scores[2, :, :30])
    relative = np.linalg.norm(calculated - reference) / max(np.linalg.norm(reference), 1e-12)
    if not np.isfinite(relative) or relative >= 1e-4:
        raise ValueError("BOLD, vertex mapping and fixed CPC scores are inconsistent.")
    args.out.mkdir(parents=True, exist_ok=False)
    total = np.zeros((2, 12, len(idx)))
    paired_n = np.zeros(12, int)
    reference_total = np.zeros((12, len(idx)))
    reference_n = np.zeros(12, int)
    spatial = np.full((participants, 2, 12, 2), np.nan)
    support = np.zeros((participants, 2, 2, 12), int)
    rows = []
    for subject in range(participants):
        maps = np.full((2, 2, 12, len(idx)), np.nan)
        reference_maps = np.full((2, 12, len(idx)), np.nan)
        for run in range(2):
            scan, pos = subject * 4 + run + 2, subject * 2 + run
            a, p = np.asarray(alpha[scan, 100:1100]), np.asarray(pred[pos])
            for values in [a, p]:
                if (
                    not np.isfinite(values).all()
                    or (values < 0).any()
                    or not np.allclose(values.sum(1), 1, atol=1e-4)
                ):
                    raise ValueError(f"Invalid probabilities for scan {scan}.")
            x = observed_scan(scan)[100:1100]
            hmm, support[subject, run, 0] = grouped_maps(x, a.argmax(1))
            decoded, support[subject, run, 1] = grouped_maps(x, p.argmax(1))
            reference_maps[run] = hmm
            common = (support[subject, run] > 0).all(0)
            maps[run, 0, common] = hmm[common]
            maps[run, 1, common] = decoded[common]
            for state in range(12):
                r, r2 = (
                    spatial_metrics(hmm[state], decoded[state])
                    if common[state]
                    else (np.nan, np.nan)
                )
                spatial[subject, run, state] = [r, r2]
                rows.append(
                    dict(
                        subject=subject,
                        scan=scan,
                        state=state + 1,
                        hmm_frames=int(support[subject, run, 0, state]),
                        decoded_frames=int(support[subject, run, 1, state]),
                        spatial_r=r,
                        spatial_r2=r2,
                    )
                )
        average = mean_valid(maps, 0)
        valid = np.isfinite(average[0, :, 0])
        total[:, valid] += average[:, valid]
        paired_n += valid
        reference = mean_valid(reference_maps, 0)
        valid = np.isfinite(reference[:, 0])
        reference_total[valid] += reference[valid]
        reference_n += valid
        if subject % 100 == 0:
            print("STATE MAPS", subject + 1, participants, flush=True)
    maps = np.divide(
        total,
        paired_n[None, :, None],
        out=np.full_like(total, np.nan),
        where=paired_n[None, :, None] > 0,
    )
    reference = np.divide(
        reference_total,
        reference_n[:, None],
        out=np.full_like(reference_total, np.nan),
        where=reference_n[:, None] > 0,
    )
    np.savez_compressed(
        args.out / "decoded_state_maps.npz",
        state_hmm=maps[0],
        state_decoded=maps[1],
        paired_participants=paired_n,
        state_reference_all=reference,
        reference_participants=reference_n,
        support=support,
    )
    participant = mean_valid(spatial, 1)
    mean = mean_valid(participant, 0)
    n = np.isfinite(participant).sum(0)
    squared = np.where(np.isfinite(participant), (participant - mean) ** 2, 0).sum(0)
    sd = np.sqrt(np.divide(squared, n - 1, out=np.full(n.shape, np.nan), where=n > 1))
    np.savez_compressed(
        args.out / "decoded_state_spatial_metrics.npz",
        participant=participant,
        mean=mean,
        sd=sd,
        n=n[:, 0],
    )
    write_rows(args.out / "decoded_state_map_by_run.csv", rows)
    write_rows(
        args.out / "decoded_state_map_summary.csv",
        [
            dict(state=k + 1, metric=name, mean=mean[k, j], sd=sd[k, j], participants=int(n[k, j]))
            for k in range(12)
            for j, name in enumerate(["spatial_r", "spatial_r2"])
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["scores", "posterior", "predictions", "basis", "bold", "out"]:
        parser.add_argument("--" + key, required=True, type=Path)
    main(parser.parse_args())
