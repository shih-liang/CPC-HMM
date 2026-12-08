"""Build Figure 2 window/feature tables from saved predictions and control fits."""

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np

WINDOWS = [1, 3, 5, 10, 20, 50]


def accuracy(labels, truth, mask):
    """Pool eligible runs within participants, then give participants equal weight."""
    participants = len(truth) // 2
    support = mask.sum(1).reshape(participants, 2).sum(1)
    hits = ((labels == truth) & mask).sum(1).reshape(participants, 2).sum(1)
    rates = np.divide(hits, support, out=np.full(participants, np.nan), where=support > 0)
    valid = rates[np.isfinite(rates)]
    n = int(support.sum())
    return dict(
        frames=n,
        correct=int(hits.sum()),
        participant_mean=float(valid.mean()) if len(valid) else np.nan,
        participant_sd=float(valid.std(ddof=1)) if len(valid) > 1 else np.nan,
        participants=len(valid),
        pooled=float(hits.sum() / n) if n else np.nan,
    ), rates


def write(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(args):
    base = args.derivatives / "wave_rsn_revision_20260906"
    predictions = args.predictions_dir or base / "data/single_frame_decoders/predictions"
    prediction_file = predictions / "complex_30_all_mse_eval_predictions.npy"
    posterior = np.load(base / "data/hmm_alpha_robust_seed2.npy", mmap_mode="r")
    if (
        posterior.ndim != 3
        or posterior.shape[1:] != (1200, 12)
        or len(posterior) == 0
        or len(posterior) % 4
    ):
        raise ValueError("Expected HMM posteriors (4*N,1200,12).")
    scans = np.array([4 * s + r for s in range(len(posterior) // 4) for r in [2, 3]])
    targets = np.asarray(posterior[scans, 100:1100])
    pred = np.load(prediction_file, mmap_mode="r")
    if pred.shape != targets.shape:
        raise ValueError("CPC predictions and HMM targets have different evaluation shapes.")
    for values in [targets, pred]:
        if (
            not np.isfinite(values).all()
            or (values < 0).any()
            or not np.allclose(values.sum(-1), 1, atol=1e-4)
        ):
            raise ValueError("Invalid posterior/decoder probabilities.")
    truth = targets.argmax(-1)
    masks = np.load(base / "revision_20260910/data/updated_consensus_masks.npz")
    np.testing.assert_array_equal(masks["test_scan_indices"], scans)
    six = masks["fits6"].astype(bool)
    if six.shape != truth.shape:
        raise ValueError("Consensus mask does not match predictions.")
    summary_file = args.output / "decoding_summary.json"
    summary = json.loads(summary_file.read_text())
    if (
        summary.get("prediction_path") != str(prediction_file.resolve())
        or summary.get("window_frames") != 1
        or summary.get("selector") != "all_mse"
    ):
        raise ValueError(
            "Run Figure 2 aggregation first using these same single-frame predictions."
        )
    outputs = ["window_accuracy.csv", "feature_accuracy.csv", "window_accuracy_difference.csv"]
    if any((args.output / name).exists() for name in outputs):
        raise FileExistsError("Preserve existing tables; use a new analysis output directory.")
    baseline = pred.argmax(-1)
    windows, features, contrasts = [], [], []
    rates = {}

    def evaluate(job, labels):
        if labels.shape != truth.shape or not np.issubdtype(labels.dtype, np.integer):
            raise ValueError(f"Invalid label array: {job}")
        if np.any(labels < 0) or np.any(labels >= 12):
            raise ValueError(f"Labels outside reference state range: {job}")
        rows = []
        for subset, mask in [("all", np.ones_like(six)), ("six_fit", six)]:
            row, participant = accuracy(labels, truth, mask)
            rows.append(dict(subset=subset, **row))
            rates[job, subset] = participant
        return rows

    reference = evaluate("complex", baseline)

    def read_job(job):
        folder = args.fits / job
        complete = json.loads((folder / "complete.json").read_text())
        if complete.get("status") != "complete" or complete.get("job") != job:
            raise ValueError(f"Incomplete or mismatched control fit: {job}")
        if complete.get("target", "robust_seed2") != "robust_seed2":
            raise ValueError(f"Different HMM target for {job}.")
        return evaluate(job, np.load(folder / "test_labels.npy", mmap_mode="r"))

    for method in ["history", "repeat"]:
        for window in WINDOWS:
            rows = reference if window == 1 else read_job(f"{method}_{window}")
            windows.extend(dict(method=method, window_frames=window, **row) for row in rows)
    for method in ["amplitude", "phase", "complex"]:
        rows = reference if method == "complex" else read_job(f"{method}_1")
        features.extend(dict(method=method, **row) for row in rows)
    for window in WINDOWS[1:]:
        for name, control in [
            ("versus_repeated_current", rates[f"repeat_{window}", "all"]),
            ("versus_original_single", rates["complex", "all"]),
        ]:
            difference = 100 * (rates[f"history_{window}", "all"] - control)
            valid = difference[np.isfinite(difference)]
            contrasts.append(
                dict(
                    window_frames=window,
                    comparison=name,
                    participants=len(valid),
                    mean_percentage_points=float(valid.mean()),
                    sd_percentage_points=float(valid.std(ddof=1)) if len(valid) > 1 else np.nan,
                )
            )
    for name, rows in zip(outputs, [windows, features, contrasts]):
        write(args.output / name, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--derivatives",
        type=Path,
        default=Path(os.environ.get("HCP_DERIVATIVES", "/configure/HCP_DERIVATIVES")),
    )
    parser.add_argument("--predictions-dir", type=Path)
    parser.add_argument("--fits", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Figure 2 analysis/results directory produced by aggregate.py",
    )
    main(parser.parse_args())
