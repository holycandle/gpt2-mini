"""Helpers for organizing TensorBoard runs.

Each training run gets its own directory:

    logs/<category>/<YYYY-MM-DD_HHMMSS>_<run_name>/
        events.out.tfevents.*
        config.json

The directory name is what TensorBoard shows as the run name, and
config.json records the hyperparameters and git commit for the run.
"""
import json
import re
import subprocess
from datetime import datetime
from pathlib import Path

from torch.utils.tensorboard import SummaryWriter

from config import LOGS_DIR, ROOT


def slugify(text):
    """Turn an arbitrary string into a filesystem-safe slug."""
    return re.sub(r"[^A-Za-z0-9]+", "-", str(text)).strip("-")


def _git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(ROOT), stderr=subprocess.DEVNULL,
        ).decode().strip()
    except Exception:
        return None


def start_run(category, run_name, config=None):
    """Create a timestamped run directory, write config.json and a
    SummaryWriter inside it. Returns (writer, run_dir)."""
    timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    run_dir = LOGS_DIR / category / f"{timestamp}_{slugify(run_name)}"
    run_dir.mkdir(parents=True, exist_ok=True)

    info = {
        "run_name": run_name,
        "category": category,
        "created": timestamp,
        "git_commit": _git_commit(),
    }
    if config:
        info["config"] = config

    payload = json.dumps(info, indent=2, ensure_ascii=False, default=str)
    (run_dir / "config.json").write_text(payload, encoding="utf-8")

    writer = SummaryWriter(log_dir=str(run_dir))
    writer.add_text("config", payload, 0)
    return writer, run_dir


def has_events(directory):
    directory = Path(directory)
    return directory.is_dir() and any(
        p.is_file() and p.name.startswith("events.out.tfevents")
        for p in directory.iterdir()
    )


def resolve_run_dir(path):
    """Return the directory containing TensorBoard events.

    If path is a category directory holding several timestamped runs, the
    most recent one (largest name) is returned.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist")
    if has_events(path):
        return path

    runs = [d for d in path.iterdir()
            if d.is_dir() and "incomplete" not in d.name and has_events(d)]
    if not runs:
        raise FileNotFoundError(f"No TensorBoard events found under {path}")
    return sorted(runs, key=lambda d: d.name)[-1]
