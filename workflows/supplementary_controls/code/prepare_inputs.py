"""Collect temporal-context, HMM reproducibility, confusion and difference controls."""

import argparse
from pathlib import Path
import shutil


def main(args):
    sources = [(args.revision / "results/hmm_reliability_pairs.csv", "hmm_reliability_pairs.csv")]
    sources.extend(
        (args.figure2 / name, name) for name in ["window_accuracy.csv", "consensus_confusion.csv"]
    )
    sources.extend(
        (args.figure3 / name, name)
        for name in ["displacement_plot_inputs.npz", "violin_statistics.csv"]
    )
    for source, _ in sources:
        if not source.is_file():
            raise FileNotFoundError(source)
    args.output.mkdir(parents=True, exist_ok=False)
    for source, name in sources:
        shutil.copy2(source, args.output / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["revision", "figure2", "figure3", "output"]:
        parser.add_argument("--" + name, type=Path, required=True)
    main(parser.parse_args())
