"""Plot metrics for regular classification fine-tuning (head + last block).

Usage:
    python -m post_training.classification_finetuning.plot_metrics_classification
    python -m post_training.classification_finetuning.plot_metrics_classification \
        --logdir logs/classification

Reads the latest run under logs/classification (or a specific run dir) and
writes figures/classification/<run_name>/classification_curves.{png,pdf}
plus one CSV per scalar tag.
"""
import argparse
from pathlib import Path

from config import LOGS_DIR
from post_training.classification_finetuning.plot_metrics_common import plot_metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logdir", type=Path, default=LOGS_DIR / "classification",
                        help="run dir, or a category dir (the latest run is used)")
    parser.add_argument("--outdir", type=Path, default=None,
                        help="default: figures/classification/<run_name>/")
    parser.add_argument("--smooth", type=float, default=0.0,
                        help="EMA smoothing weight in [0, 1); 0 keeps raw curves")
    args = parser.parse_args()

    png_path, pdf_path = plot_metrics(
        args.logdir, args.outdir, args.smooth,
        show_baseline=False,
        filename_prefix="classification_curves",
    )
    print(f"Saved {png_path}")
    print(f"Saved {pdf_path}")
    print(f"CSV files are in {png_path.parent}")


if __name__ == "__main__":
    main()
