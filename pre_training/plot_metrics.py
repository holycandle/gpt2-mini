"""Export pretraining metrics from TensorBoard event files and plot them.

Usage:
    python -m pre_training.plot_metrics \
        --logdir logs/pre_training \
        --outdir figures/pre_training

Produces:
    figures/pre_training/
        loss_vs_step.png / .pdf
        (plus one CSV per scalar tag, e.g. loss_train.csv, lr.csv, ...)
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")           # headless-safe (servers, notebooks, CI)
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from config import LOGS_DIR, ROOT
from run_utils import resolve_run_dir

SCALAR_TAGS = [
    "loss/train", "loss/val",
    "loss/train_by_tokens", "loss/val_by_tokens",
    "lr", "grad_norm",
]


def load_scalars(log_dir, tags=SCALAR_TAGS):
    """Return {tag: (steps, values)} for the tags present in log_dir."""
    accumulator = EventAccumulator(str(log_dir), size_guidance={"scalars": 0})
    accumulator.Reload()
    available = set(accumulator.Tags().get("scalars", []))
    data = {}
    for tag in tags:
        if tag in available:
            events = accumulator.Scalars(tag)
            data[tag] = ([e.step for e in events], [e.value for e in events])
    return data


def export_csv(data, out_dir):
    """Write one CSV per scalar tag so the raw numbers are reproducible."""
    for tag, (steps, values) in data.items():
        path = out_dir / f"{tag.replace('/', '_')}.csv"
        with open(path, "w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["step", "value"])
            writer.writerows(zip(steps, values))


def _ema(values, weight):
    """Exponential moving average, like TensorBoard's smoothing."""
    if weight <= 0 or not values:
        return values
    smoothed, last = [], values[0]
    for value in values:
        last = last * weight + (1 - weight) * value
        smoothed.append(last)
    return smoothed


def plot_metrics(log_dir, out_dir=None, smooth=0.0):
    log_dir = resolve_run_dir(log_dir)
    data = load_scalars(log_dir)
    if not data:
        raise RuntimeError(f"No scalar data found in {log_dir}")

    if out_dir is None:
        out_dir = ROOT / "figures" / log_dir.parent.name / log_dir.name
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "legend.fontsize": 9,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "figure.dpi": 110,
    })

    # solid = train, dashed = val: still distinguishable in grayscale
    styles = {
        "train": dict(color="tab:blue", linestyle="-"),
        "val": dict(color="tab:red", linestyle="--"),
    }

    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    ax_loss, ax_tokens, ax_lr, ax_grad = axes.flat

    # --- loss vs step ---------------------------------------------------
    for label in ("train", "val"):
        tag = f"loss/{label}"
        if tag not in data:
            continue
        steps, values = data[tag]
        ax_loss.plot(steps, values, lw=0.9, alpha=0.25, **styles[label])
        ax_loss.plot(steps, _ema(values, smooth), lw=1.8, label=label, **styles[label])
    ax_loss.set_title("Loss vs step")
    ax_loss.set_xlabel("step")
    ax_loss.set_ylabel("cross-entropy loss")
    ax_loss.grid(alpha=0.3)

    # mark the best-validation checkpoint and the overfitting region
    if "loss/val" in data:
        val_steps, val_values = data["loss/val"]
        best_idx = min(range(len(val_values)), key=val_values.__getitem__)
        best_step, best_val = val_steps[best_idx], val_values[best_idx]
        ax_loss.axvline(best_step, color="gray", ls=":", lw=1)
        ax_loss.axvspan(best_step, val_steps[-1], color="tab:red", alpha=0.05)
        ax_loss.annotate(
            f"best val {best_val:.2f} @ step {best_step}",
            xy=(best_step, best_val),
            xytext=(12, 30),
            textcoords="offset points",
            fontsize=9,
            color="dimgray",
            arrowprops=dict(arrowstyle="->", lw=0.8, color="dimgray"),
        )
    ax_loss.legend(loc="upper right")

    # --- loss vs tokens seen -------------------------------------------
    for label in ("train", "val"):
        tag = f"loss/{label}_by_tokens"
        if tag not in data:
            continue
        tokens, values = data[tag]
        ax_tokens.plot(tokens, values, lw=0.9, alpha=0.25, **styles[label])
        ax_tokens.plot(tokens, _ema(values, smooth), lw=1.8, label=label, **styles[label])
    ax_tokens.set_title("Loss vs tokens seen")
    ax_tokens.set_xlabel("tokens seen (millions)")
    ax_tokens.set_ylabel("cross-entropy loss")
    ax_tokens.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x / 1e6:g}M"))
    ax_tokens.legend(loc="upper right")
    ax_tokens.grid(alpha=0.3)

    # --- learning rate schedule ----------------------------------------
    if "lr" in data:
        steps, values = data["lr"]
        ax_lr.plot(steps, values, color="tab:orange", lw=1.8)
        peak_idx = max(range(len(values)), key=values.__getitem__)
        ax_lr.annotate(
            f"peak {values[peak_idx]:.1e}",
            xy=(steps[peak_idx], values[peak_idx]),
            xytext=(10, -22),
            textcoords="offset points",
            fontsize=9,
            color="dimgray",
        )
        ax_lr.set_title("Learning rate (warmup + cosine decay)")
        ax_lr.set_xlabel("step")
        ax_lr.set_ylabel("learning rate")
        ax_lr.grid(alpha=0.3)
    else:
        ax_lr.axis("off")

    # --- gradient norm ---------------------------------------------------
    if "grad_norm" in data:
        steps, values = data["grad_norm"]
        ax_grad.plot(steps, values, color="tab:green", lw=0.7, alpha=0.35)
        ax_grad.plot(steps, _ema(values, 0.95), color="tab:green", lw=1.6,
                     label="grad norm (EMA)")
        ax_grad.axhline(1.0, color="gray", ls="--", lw=1.0,
                        label="clip max_norm=1.0")
        ax_grad.set_title("Gradient norm (before clipping)")
        ax_grad.set_xlabel("step")
        ax_grad.set_ylabel("grad norm")
        ax_grad.legend(loc="upper right")
        ax_grad.grid(alpha=0.3)
    else:
        ax_grad.axis("off")

    fig.tight_layout()
    png_path = out_dir / "pretraining_curves.png"
    pdf_path = out_dir / "pretraining_curves.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    export_csv(data, out_dir)
    return png_path, pdf_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logdir", type=Path, default=LOGS_DIR / "pretraining",
                        help="run dir, or a category dir (the latest run is used)")
    parser.add_argument("--outdir", type=Path, default=None,
                        help="default: figures/<category>/<run_name>/")
    parser.add_argument("--smooth", type=float, default=0.0,
                        help="EMA smoothing weight in [0, 1); 0 keeps raw curves")
    args = parser.parse_args()

    png_path, pdf_path = plot_metrics(args.logdir, args.outdir, args.smooth)
    print(f"Saved {png_path}")
    print(f"Saved {pdf_path}")
    print(f"CSV files are in {png_path.parent}")


if __name__ == "__main__":
    main()
