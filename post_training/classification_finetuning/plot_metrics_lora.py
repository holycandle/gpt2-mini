"""Plot metrics for LoRA classification fine-tuning.

Usage:
    python -m post_training.classification_finetuning.plot_metrics_lora
    python -m post_training.classification_finetuning.plot_metrics_lora \
        --logdir logs/lora_classification

Same panels as the regular fine-tuning figure, plus the pre-training baseline
accuracy (epoch 0) recorded by the LoRA script, so the jump from the frozen
random head to the fine-tuned model is visible.
Writes figures/lora_classification/<run_name>/lora_curves.{png,pdf}
plus one CSV per scalar tag.
"""
import argparse
from pathlib import Path

from config import LOGS_DIR
from post_training.classification_finetuning.plot_metrics_common import plot_metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logdir", type=Path, default=LOGS_DIR / "lora_classification",
                        help="run dir, or a category dir (the latest run is used)")
    parser.add_argument("--outdir", type=Path, default=None,
                        help="default: figures/lora_classification/<run_name>/")
    parser.add_argument("--smooth", type=float, default=0.0,
                        help="EMA smoothing weight in [0, 1); 0 keeps raw curves")
    args = parser.parse_args()

    png_path, pdf_path = plot_metrics(
        args.logdir, args.outdir, args.smooth,
        show_baseline=True,
        filename_prefix="lora_curves",
    )
    print(f"Saved {png_path}")
    print(f"Saved {pdf_path}")
    print(f"CSV files are in {png_path.parent}")


if __name__ == "__main__":
    main()
