"""Summarize single-frame current-state accuracy near HMM transitions."""

import argparse
import csv
from pathlib import Path

import numpy as np


def nearest_transition(labels):
    """Signed distance to the nearest first frame of a new state; ties go earlier."""
    arrivals = np.flatnonzero(labels[1:] != labels[:-1]) + 1
    if not len(arrivals):
        return np.full(len(labels), np.inf)
    t = np.arange(len(labels))
    pos = np.searchsorted(arrivals, t)
    left = arrivals[np.maximum(pos - 1, 0)]
    right = arrivals[np.minimum(pos, len(arrivals) - 1)]
    return t - np.where(abs(t - left) <= abs(t - right), left, right)


def summarize(posterior, predictions, output):
    """Count each core frame once, using transitions from the entire same run."""
    if (
        posterior.ndim != 3
        or posterior.shape[1:] != (1200, 12)
        or len(posterior) == 0
        or len(posterior) % 4
    ):
        raise ValueError("Expected HMM posteriors (4*N,1200,12).")
    participants = len(posterior) // 4
    if predictions.shape != (2 * participants, 1000, 12):
        raise ValueError("Predictions must follow participant × REST2_LR/RL, frames 100:1100.")
    output.mkdir(parents=True, exist_ok=True)
    if (output / "transition_distance_accuracy.csv").exists():
        raise FileExistsError("Use a new timing output directory.")
    lags = np.arange(-10, 11)
    counts = np.zeros((participants, len(lags)), np.int64)
    hits = np.zeros_like(counts)
    states = np.zeros((len(lags), 12), np.int64)
    overall = np.zeros((participants, 2))
    for subject in range(participants):
        for run in range(2):
            a = np.asarray(posterior[4 * subject + 2 + run])
            p = np.asarray(predictions[2 * subject + run])
            for values in [a, p]:
                if (
                    not np.isfinite(values).all()
                    or np.any(values < 0)
                    or not np.allclose(values.sum(-1), 1, atol=1e-4)
                ):
                    raise ValueError("Invalid HMM/decoder probabilities.")
            y, guess = a.argmax(-1), p.argmax(-1)
            correct = y[100:1100] == guess
            overall[subject, run] = correct.mean()
            distance = nearest_transition(y)[100:1100]
            for k, lag in enumerate(lags):
                keep = distance == lag
                counts[subject, k] += keep.sum()
                hits[subject, k] += correct[keep].sum()
                states[k] += np.bincount(y[100:1100][keep], minlength=12)
    rates = np.divide(hits, counts, out=np.full(counts.shape, np.nan), where=counts > 0)
    rows = []
    for k, lag in enumerate(lags):
        valid = rates[np.isfinite(rates[:, k]), k]
        n = int(counts[:, k].sum())
        rows.append(
            dict(
                lag_frames=int(lag),
                lag_seconds=float(lag * 0.72),
                mean=float(valid.mean()) if len(valid) else np.nan,
                sd=float(valid.std(ddof=1)) if len(valid) > 1 else np.nan,
                participants=len(valid),
                frames=n,
                correct=int(hits[:, k].sum()),
                pooled=float(hits[:, k].sum() / n) if n else np.nan,
            )
        )
    with (output / "transition_distance_accuracy.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(
        output / "transition_distance_accuracy.npz",
        lags=lags,
        participant_accuracy=rates,
        counts=counts,
        hits=hits,
        state_counts=states,
        all_accuracy=overall.mean(1),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["posterior", "predictions", "output"]:
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    summarize(
        np.load(args.posterior, mmap_mode="r"),
        np.load(args.predictions, mmap_mode="r"),
        args.output,
    )
