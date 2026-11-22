"""Segmentation pipeline. Run all steps or any subset:

    python3 main.py                                  # inspect, train, test
    python3 main.py --steps train test
    python3 main.py --steps test --ckpt runs/x/best.pt
    python3 main.py --steps predict --input imgs/

Data flow:
    data/<fruit> store (seg/store.py, filled by tools/import_data.py) ─ images, masks, classes, split
    config.yaml ─ fruit, data root, model, train params
      inspect   store + split ──> split sizes, class histogram
      train     train/val     ──> data.make_loaders ──> model.build_model ──> runs/<name>_<time>/best.pt
      test      best.pt + store test/ ──> per-class IoU, mIoU
      predict   best.pt + image folder ──> class-id masks + overlays

Reproduce a run: python3 main.py -c runs/<fruit>_<name>_<time>/config.yaml
"""
import argparse
from pathlib import Path

from seg import inspect_data, load_cfg, predict, test, timing, train
from seg.timing import timed

STEPS = ["inspect", "train", "test", "predict"]


def main():
    args = parse_args()
    timing.VERBOSE = args.verbose
    cfg = load_cfg(args.config)
    latest = sorted(Path("runs").glob(f"{cfg['fruit']}_{cfg['run_name']}_*/best.pt"))
    ckpt = args.ckpt or (latest[-1] if latest else None)
    if not ckpt and "train" not in args.steps and {"test", "predict"} & set(args.steps):
        raise SystemExit("no checkpoint: pass --ckpt or train first")

    if "inspect" in args.steps:
        with timed("inspect"):
            inspect_data.run(cfg)
    if "train" in args.steps:
        with timed("train"):
            ckpt = train.run(cfg)
    if "test" in args.steps:
        with timed(f"test ({ckpt})"):
            test.run(cfg, ckpt, args.split)
    if "predict" in args.steps:
        with timed(f"predict ({ckpt})"):
            predict.run(cfg, ckpt, args.input, args.out)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("-c", "--config", default="config.yaml")
    p.add_argument("--steps", nargs="+", choices=STEPS, default=["inspect", "train", "test"])
    p.add_argument("--ckpt", help="default: newest runs/<fruit>_<run_name>_*/best.pt")
    p.add_argument("--split", default="test", help="split for the test step")
    p.add_argument("--input", help="image folder for predict")
    p.add_argument("--out", default="preds")
    p.add_argument("-v", "--verbose", action="store_true", help="log steps and timings")
    args = p.parse_args()
    if "predict" in args.steps and not args.input:
        p.error("--input required for predict")
    return args


if __name__ == "__main__":
    main()
