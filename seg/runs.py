"""Run folder schema: the one definition of its layout and files.

A run is everything about one trained model; data/ is the source, runs/ is derived and can be deleted.

    runs/<fruit>_<run_name>_<time>/
      config.yaml              the settings that made it (reproduce with main.py -c)
      best.pt, last.pt         weights of the best-val epoch and of the final epoch
      train_metrics.csv        one row per epoch, columns = METRIC_FIELDS: train loss (lower = better
                               fit to train images), val mIoU and pixel accuracy (higher = better on val)
      preds/<input>/           predict output for one input folder, see seg/predict.py; <input> is
                               its path with / as _ (relative to the repo, or absolute if outside it)
      preds/inputs.txt         "<input><TAB><exact path>" per folder, since <input> can't be reversed
"""
import csv
import shutil
import time
from pathlib import Path

import yaml

from seg import DERIVED

ROOT = Path("runs")
METRIC_FIELDS = ["epoch", "loss", "val_miou", "val_acc"]


def create(cfg):
    run = ROOT / f"{cfg['fruit']}_{cfg['run_name']}_{time.strftime('%Y%m%d_%H%M%S')}"
    run.mkdir(parents=True)
    config_file(run).write_text(yaml.safe_dump({k: v for k, v in cfg.items() if k not in DERIVED}, sort_keys=False))
    with open(run / "train_metrics.csv", "w", newline="") as f:
        csv.writer(f).writerow(METRIC_FIELDS)
    return run


def latest(fruit, run_name="*"):
    """Newest run with a best.pt, by the time in its name; None if there is none."""
    found = sorted((p.parent for p in ROOT.glob(f"{fruit}_{run_name}_*/best.pt")), key=lambda r: r.name[-15:])
    return found[-1] if found else None


def config_file(run):
    return Path(run) / "config.yaml"


def best_ckpt(run):
    return Path(run) / "best.pt"


def last_ckpt(run):
    return Path(run) / "last.pt"


def add_metrics(run, epoch, loss, miou, acc):
    with open(Path(run) / "train_metrics.csv", "a", newline="") as f:
        csv.writer(f).writerow([epoch] + [f"{v:.4f}" for v in (loss, miou, acc)])


def preds_dir(run, input_dir):
    """Empty preds/<input>/ (old files would outlive images removed from the input) and record its path."""
    src = Path(input_dir).resolve()
    short = src != Path.cwd() and src.is_relative_to(Path.cwd())  # repo root itself would give an empty name
    name = "_".join(p for p in (src.relative_to(Path.cwd()) if short else src).parts if p != "/")
    out = Path(run) / "preds" / name
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    index, line = out.parent / "inputs.txt", f"{name}\t{src}\n"
    if line not in (index.read_text() if index.exists() else ""):
        with open(index, "a") as f:
            f.write(line)
    return out
