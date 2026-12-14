"""Plot classification / LoRA fine-tuning metrics from TensorBoard event files.

Usage:
    python -m post_training.classification_finetuning.plot_metrics \
        --logdir logs/lora_classification \
        --outdir figures/lora_classification

Produces PNG (300 dpi), PDF (vector) and one CSV per scalar tag.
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
    "loss/train_by_examples", "loss/val_by_examples",
    "lr",
    "accuracy/train", "accuracy/val",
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
    ax_loss, ax_acc, ax_gap, ax_lr = axes.flat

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

    if "loss/val" in data:
        val_steps, val_values = data["loss/val"]
        best_idx = min(range(len(val_values)), key=val_values.__getitem__)
        best_step, best_val = val_steps[best_idx], val_values[best_idx]
        ax_loss.axvline(best_step, color="gray", ls=":", lw=1)
        ax_loss.axvspan(best_step, val_steps[-1], color="tab:red", alpha=0.05)
        # keep the label inside the axes when the best point is the last one
        if best_idx == len(val_values) - 1:
            xytext, ha = (-14, 32), "right"
        else:
            xytext, ha = (12, 30), "left"
        ax_loss.annotate(
            f"best val {best_val:.3f} @ step {best_step}",
            xy=(best_step, best_val),
            xytext=xytext,
            textcoords="offset points",
            ha=ha,
            fontsize=9,
            color="dimgray",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8),
            arrowprops=dict(arrowstyle="->", lw=0.8, color="dimgray"),
        )
    ax_loss.legend(loc="upper right")

    # --- accuracy per epoch ---------------------------------------------
    for label in ("train", "val"):
        tag = f"accuracy/{label}"
        if tag not in data:
            continue
        epochs, values = data[tag]
        ax_acc.plot(epochs, values, marker="o", ms=5, lw=1.8,
                    label=label, **styles[label])
        ax_acc.annotate(f"{values[-1]*100:.1f}%",
                        xy=(epochs[-1], values[-1]),
                        xytext=(-8, 8), textcoords="offset points", ha="right",
                        fontsize=9, color=styles[label]["color"])
    ax_acc.set_title("Accuracy per epoch")
    ax_acc.set_xlabel("epoch")
    ax_acc.set_ylabel("accuracy")
    ax_acc.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y*100:.0f}%"))
    if "accuracy/train" in data:
        epochs = data["accuracy/train"][0]
        ax_acc.set_xticks(sorted(set(epochs)))
        ax_acc.set_xlim(epochs[0] - 0.3, epochs[-1] + 0.3)
    ax_acc.legend(loc="lower right")
    ax_acc.grid(alpha=0.3)

    # --- generalization gap (val - train) -------------------------------
    if "loss/train" in data and "loss/val" in data:
        train_map = dict(zip(*data["loss/train"]))
        val_map = dict(zip(*data["loss/val"]))
        common = sorted(set(train_map) & set(val_map))
        gap = [val_map[s] - train_map[s] for s in common]

        ax_gap.plot(common, gap, color="tab:purple", lw=1.8)
        ax_gap.fill_between(common, 0, gap, color="tab:purple", alpha=0.12)
        ax_gap.axhline(0, color="gray", lw=0.8)
        ax_gap.set_title("Generalization gap (val - train)")
        ax_gap.set_xlabel("step")
        ax_gap.set_ylabel("loss gap")
        ax_gap.grid(alpha=0.3)

        max_idx = max(range(len(gap)), key=gap.__getitem__)
        ax_gap.annotate(
            f"max {gap[max_idx]:.3f} @ step {common[max_idx]}",
            xy=(common[max_idx], gap[max_idx]),
            xytext=(-10, -18),
            textcoords="offset points",
            ha="right",
            fontsize=9,
            color="dimgray",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8),
        )

        with open(out_dir / "generalization_gap.csv", "w", newline="",
                  encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["step", "gap"])
            writer.writerows(zip(common, gap))
    else:
        ax_gap.axis("off")

    # --- learning rate ---------------------------------------------------
    if "lr" in data:
        steps, values = data["lr"]
        ax_lr.plot(steps, values, color="tab:orange", lw=1.8)
        if max(values) - min(values) < 1e-12:
            ax_lr.text(0.5, 0.5, f"constant {values[0]:.1e}\n(no scheduler)",
                       transform=ax_lr.transAxes, ha="center", va="center",
                       color="dimgray")
            ax_lr.set_ylim(values[0] * 0.7, values[0] * 1.3)
        ax_lr.set_title("Learning rate")
        ax_lr.set_xlabel("step")
        ax_lr.set_ylabel("learning rate")
        ax_lr.grid(alpha=0.3)
    else:
        ax_lr.axis("off")

    fig.tight_layout()
    png_path = out_dir / "classification_curves.png"
    pdf_path = out_dir / "classification_curves.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    export_csv(data, out_dir)
    return png_path, pdf_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logdir", type=Path, default=LOGS_DIR / "lora_classification",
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
