"""Place generated Figure 2 summaries and its fixed example beside the renderer."""

import argparse
import csv
import json
import shutil
from pathlib import Path
import numpy as np
from aggregate import prediction_path


def main(analysis, revision, derivatives, output, predictions_dir=None):
    if predictions_dir is None:
        predictions_dir = derivatives / "data/single_frame_decoders/predictions"
    prediction_file = prediction_path(predictions_dir)
    summary = json.loads((analysis / "results/decoding_summary.json").read_text())
    if summary.get("prediction_path") != str(prediction_file.resolve()):
        raise ValueError("Example predictions must match the Figure 2 decoding summaries.")
    output.mkdir(parents=True, exist_ok=True)
    names = [
        "decoding_summary.json",
        "state_profiles.npz",
        "cpc_count_accuracy.csv",
        "confusion.csv",
        "consensus_confusion.csv",
        "window_accuracy.csv",
        "feature_accuracy.csv",
        "window_accuracy_difference.csv",
        "aggregation_complete.json",
        "comparison_complete.json",
    ]
    sources = [(analysis / "results" / n, output / n) for n in names]
    sources += [
        (revision / "results" / n, output / n)
        for n in ["cpca_acquisition_subspaces.csv", "hmm_reliability_pairs.csv"]
    ]
    for source, target in sources:
        if not source.is_file():
            raise FileNotFoundError(source)
        if source.resolve() != target.resolve():
            shutil.copy2(source, target)
    alpha = np.load(derivatives / "data/hmm_alpha_robust_seed2.npy", mmap_mode="r")
    pred = np.load(prediction_file, mmap_mode="r")
    assert pred.shape == (len(alpha) // 2, 1000, 12)
    with (output / "Figure3_example_posteriors.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["frame"]
            + [f"HMM_state{k}" for k in range(1, 13)]
            + [f"CPCA30_state{k}" for k in range(1, 13)]
        )
        writer.writerows(np.c_[np.arange(300, 500), alpha[2, 300:500], pred[0, 200:400]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["analysis", "revision", "derivatives", "output"]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--predictions-dir", type=Path)
    a = parser.parse_args()
    main(a.analysis, a.revision, a.derivatives, a.output, a.predictions_dir)
