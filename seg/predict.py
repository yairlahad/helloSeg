"""Run a checkpoint on unlabeled images: writes <stem>.png (class ids) and <stem>_vis.jpg (overlay)
into the checkpoint's run, under preds/ (layout: seg/runs.py).

<stem>.png looks black (pixel = class id 0..N) and is for code: same format as store masks,
so it can be scored against labels or used downstream.
<stem>_vis.jpg is for people: the image with the predicted class colours blended on top.
"""
from pathlib import Path

import cv2
import numpy as np
import torch

from seg import device, runs
from seg.data import EXTS, read_image, transforms
from seg.model import build_model


def run(cfg, ckpt, input_dir):
    dev = device()
    model = build_model(cfg, ckpt).to(dev).eval()
    tf = transforms(cfg, train=False)
    palette = np.random.default_rng(0).integers(0, 255, (len(cfg["classes"]), 3), dtype=np.uint8)
    palette[0] = 0
    out = runs.preds_dir(Path(ckpt).parent, input_dir)

    for path in sorted(Path(input_dir).iterdir()):
        if path.suffix.lower() not in EXTS:
            continue
        img = read_image(path)
        with torch.no_grad():
            pred = model(tf(image=img)["image"][None].to(dev)).argmax(1)[0].cpu().numpy().astype(np.uint8)
        pred = cv2.resize(pred, img.shape[1::-1], interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(str(out / f"{path.stem}.png"), pred)
        vis = cv2.addWeighted(img, 0.6, palette[pred], 0.4, 0)
        cv2.imwrite(str(out / f"{path.stem}_vis.jpg"), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
    print(f"saved to {out}")
