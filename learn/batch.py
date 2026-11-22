"""One image: what the network gets (x), the correct answer (y), and a trained network's answer.

    python3 -m learn.batch <id>                 # newest run of config.yaml's fruit
    python3 -m learn.batch <id> runs/<run>      # a specific run

Uses the run's best.pt and its config.yaml; the id is within that run's fruit store.
No augmentation, so x is the file as on disk. Val/test images (not trained on) are the fair ones to look at.
"""
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from matplotlib.patches import Patch

from seg import load_cfg, store
from seg.data import read_image, read_mask, transforms
from seg.metrics import ConfMat
from seg.model import build_model


def show_sample(i, run=None):
    if not run:
        fruit = load_cfg("config.yaml")["fruit"]
        run = sorted(Path("runs").glob(f"{fruit}_*/best.pt"), key=lambda p: p.stat().st_mtime)[-1].parent
    run = Path(run)
    cfg = load_cfg(run / "config.yaml")
    root, names = cfg["store"], cfg["classes"]
    row = store.source_of(root, i)
    img = read_image(store.image_file(root, row))
    mask = read_mask(store.mask_file(root, row))
    print(f"image    {store.stem(int(i))}  ({cfg['fruit']}: {row['source']}/{row['frame']}, {row['part']} split)")
    print(f"weights  {run}/best.pt")

    out = transforms(cfg, train=False)(image=img, mask=mask)
    x, y = out["image"], out["mask"].long()
    with torch.no_grad():
        logits = build_model(cfg, run / "best.pt").eval()(x[None])[0]
    pred = logits.argmax(0)
    print(f"x        {tuple(x.shape)}  input: 3 colour channels x H x W")
    print(f"y        {tuple(y.shape)}  mask: one class id per pixel")
    print(f"logits   {tuple(logits.shape)}  output: one score per class per pixel")
    cm = ConfMat(len(names), cfg["data"]["ignore_index"])
    cm.update(pred, y)
    print("IoU      overlap / union of prediction and mask, per class (- = class in neither):")
    for n, v in zip(names, cm.iou().tolist()):
        print(f"           {n:14s} {'-' if math.isnan(v) else f'{v:.0%}'}")
    print(f"mIoU     {cm.miou():.0%}  (mean of the above)")

    cmap = plt.get_cmap("tab20", len(names))
    kw = dict(cmap=cmap, vmin=0, vmax=len(names) - 1, interpolation="nearest")
    conf = logits.softmax(0).max(0).values  # probability of the winning class
    _, ax = plt.subplots(2, 2, figsize=(14, 10))
    ax[0, 0].imshow(y, **kw), ax[0, 0].set_title("y: mask (label)")
    ax[0, 1].imshow(pred, **kw), ax[0, 1].set_title("prediction")
    ax[0, 1].legend(handles=[Patch(color=cmap(c), label=f"{c} {n}") for c, n in enumerate(names)],
                    loc="center left", bbox_to_anchor=(1, 0.5))
    ax[1, 0].imshow(img), ax[1, 0].set_title("x: image")
    h = ax[1, 1].imshow(conf, cmap="viridis", vmin=0, vmax=1)
    ax[1, 1].set_title("confidence: probability of the predicted class")
    plt.colorbar(h, ax=ax[1, 1], fraction=0.035)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    if not 2 <= len(sys.argv) <= 3:
        sys.exit(__doc__)
    show_sample(*sys.argv[1:])
