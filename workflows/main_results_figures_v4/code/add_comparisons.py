"""Summarize single-frame decoding across CPC counts for Figure 2d."""

import argparse
import json
from pathlib import Path

import numpy as np
from aggregate import (
    DEFAULT_PREDICTIONS,
    check_probabilities,
    evaluation_inputs,
    mean_valid,
    prediction_path,
    write_csv,
)

RANKS = [3, 5, 10, 20, 30, 40, 50]


def main(out, predictions_dir=DEFAULT_PREDICTIONS):
    result = out / "results"
    summary = json.loads((result / "decoding_summary.json").read_text())
    if summary.get("prediction_path") != str(prediction_path(predictions_dir).resolve()):
        raise ValueError("Use the same CPC30 predictions as the preceding aggregation.")
    if (result / "cpc_count_accuracy.csv").exists():
        raise FileExistsError("Use a new Figure 2 analysis directory.")
    alpha, _, scans, six = evaluation_inputs(predictions_dir)
    targets = np.asarray(alpha[scans, 100:1100])
    check_probabilities(targets)
    y = targets.argmax(-1)
    participants = len(scans) // 2
    rows = []
    for k in RANKS:
        pred = np.load(prediction_path(predictions_dir, k), mmap_mode="r")
        if pred.shape != targets.shape:
            raise ValueError(f"Misaligned predictions for CPC count {k}.")
        check_probabilities(pred)
        correct = pred.argmax(-1) == y
        for subset, mask in [("six_fit", six), ("all", np.ones_like(six))]:
            n, hits = mask.sum(1), (correct & mask).sum(1)
            run = np.divide(hits, n, out=np.full(len(scans), np.nan), where=n > 0)
            # Preserve the component-count panel's equal available-run estimator.
            participant = mean_valid(run.reshape(participants, 2), 1)
            valid = participant[np.isfinite(participant)]
            rows.append(
                dict(
                    components=k,
                    subset=subset,
                    frames=int(n.sum()),
                    correct=int(hits.sum()),
                    accuracy=float(hits.sum() / n.sum()) if n.sum() else np.nan,
                    participant_mean=float(valid.mean()) if len(valid) else np.nan,
                    participant_sd=float(valid.std(ddof=1)) if len(valid) > 1 else np.nan,
                    selector="all_mse",
                    window_frames=1,
                    participants=len(valid),
                )
            )
    write_csv(result / "cpc_count_accuracy.csv", rows)
    (result / "comparison_complete.json").write_text(
        json.dumps(
            dict(
                status="PASS",
                window_frames=1,
                selector="all_mse",
                prediction_path=str(prediction_path(predictions_dir).resolve()),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--predictions-dir", type=Path, default=DEFAULT_PREDICTIONS)
    args = parser.parse_args()
    main(args.output, args.predictions_dir)
