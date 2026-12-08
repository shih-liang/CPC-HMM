"""Aggregate state profiles and separate all-frame/six-fit confusion matrices."""

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np

P = (
    Path(os.environ.get("HCP_DERIVATIVES", "/configure/HCP_DERIVATIVES"))
    / "wave_rsn_revision_20260906"
)
DEFAULT_PREDICTIONS = P / "data/single_frame_decoders/predictions"


def prediction_path(directory, components=30):
    return Path(directory) / f"complex_{components}_all_mse_eval_predictions.npy"


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def mean_valid(a, axis=0):
    a = np.asarray(a)
    valid = np.isfinite(a)
    n = valid.sum(axis)
    return np.divide(
        np.where(valid, a, 0).sum(axis),
        n,
        out=np.full(np.shape(n), np.nan, dtype=np.result_type(a.dtype, float)),
        where=n > 0,
    )


def check_probabilities(a):
    if not np.isfinite(a).all() or np.any(a < 0) or not np.allclose(a.sum(-1), 1, atol=1e-4):
        raise ValueError("Invalid posterior/decoder probabilities.")


def evaluation_inputs(predictions_dir):
    alpha = np.load(P / "data/hmm_alpha_robust_seed2.npy", mmap_mode="r")
    if alpha.ndim != 3 or alpha.shape[1:] != (1200, 12) or len(alpha) == 0 or len(alpha) % 4:
        raise ValueError("Expected HMM posteriors (4*N,1200,12).")
    scans = np.array([4 * s + r for s in range(len(alpha) // 4) for r in [2, 3]])
    masks = np.load(P / "revision_20260910/data/updated_consensus_masks.npz")
    np.testing.assert_array_equal(scans, masks["test_scan_indices"])
    mask = masks["fits6"].astype(bool)
    pred = np.load(prediction_path(predictions_dir), mmap_mode="r")
    if mask.shape != (len(scans), 1000) or pred.shape != (len(scans), 1000, 12):
        raise ValueError("Evaluation mask, predictions and HMM scans are not aligned.")
    return alpha, pred, scans, mask


def confusion_rows(matrix):
    support = matrix.sum(1, keepdims=True)
    fractions = np.divide(matrix, support, out=np.full(matrix.shape, np.nan), where=support > 0)
    return [
        dict(
            state=i + 1,
            predicted_state=j + 1,
            count=int(matrix[i, j]),
            row_fraction=fractions[i, j],
            support=int(support[i, 0]),
        )
        for i in range(12)
        for j in range(12)
    ]


def main(out, predictions_dir=DEFAULT_PREDICTIONS):
    result = out / "results"
    result.mkdir(parents=True, exist_ok=True)
    if (result / "decoding_summary.json").exists():
        raise FileExistsError("Use a new Figure 2 analysis directory.")
    alpha, pred, scans, mask = evaluation_inputs(predictions_dir)
    participants = len(scans) // 2
    scores = np.load(P / "data/cpca_scores_200.npy", mmap_mode="r")
    if (
        scores.ndim != 3
        or scores.shape[:2] != alpha.shape[:2]
        or scores.shape[2] < 30
        or not np.iscomplexobj(scores)
    ):
        raise ValueError("CPC scores are not aligned with HMM runs.")
    amplitude = np.full((2, len(scans), 12, 30), np.nan)
    phase = np.full(amplitude.shape, np.nan + 0j)
    counts = np.zeros((2, len(scans), 12), int)
    confusion = np.zeros((2, 12, 12), np.int64)
    for pos, scan in enumerate(scans):
        c = np.asarray(scores[scan, 100:1100, :30], dtype=np.complex128)
        a, p = np.asarray(alpha[scan, 100:1100]), np.asarray(pred[pos])
        check_probabilities(a)
        check_probabilities(p)
        if not np.isfinite(c).all():
            raise ValueError(f"Non-finite CPC coefficients in scan {scan}.")
        y, guess = a.argmax(-1), p.argmax(-1)
        amp = abs(c)
        normalized = amp / np.maximum(amp.mean(0), 1e-12)
        unit = c / np.maximum(amp, 1e-12)
        for kind, keep in enumerate([mask[pos], np.ones(1000, bool)]):
            confusion[kind] += np.bincount((12 * y + guess)[keep], minlength=144).reshape(12, 12)
            for state in range(12):
                selected = keep & (y == state)
                counts[kind, pos, state] = selected.sum()
                if selected.any():
                    amplitude[kind, pos, state] = normalized[selected].mean(0)
                    phase[kind, pos, state] = unit[selected].mean(0)
    profiles = {}
    for kind, name in enumerate(["six_fit", "all_reference"]):
        profiles[name + "_amplitude"] = mean_valid(
            mean_valid(amplitude[kind].reshape(participants, 2, 12, 30), 1)
        )
        profiles[name + "_phase"] = mean_valid(
            mean_valid(phase[kind].reshape(participants, 2, 12, 30), 1)
        )
    np.savez_compressed(result / "state_profiles.npz", **profiles)
    for name, matrix in [
        ("confusion.csv", confusion[1]),
        ("consensus_confusion.csv", confusion[0]),
    ]:
        write_csv(result / name, confusion_rows(matrix))
    cm, all_cm = confusion
    n, all_n = int(cm.sum()), int(all_cm.sum())
    summary = dict(
        window_frames=1,
        selector="all_mse",
        prediction_path=str(prediction_path(predictions_dir).resolve()),
        accuracy=float(np.trace(cm) / n) if n else np.nan,
        frames=n,
        total_frames=all_n,
        coverage=n / all_n,
        all_frame_accuracy=float(np.trace(all_cm) / all_n),
        participants=participants,
        states=12,
    )
    (result / "decoding_summary.json").write_text(json.dumps(summary, indent=2))
    (result / "aggregation_complete.json").write_text(
        json.dumps(dict(status="PASS", **summary), indent=2)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--predictions-dir", type=Path, default=DEFAULT_PREDICTIONS)
    args = parser.parse_args()
    main(args.output, args.predictions_dir)
