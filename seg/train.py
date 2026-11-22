import csv
import time
from pathlib import Path

import segmentation_models_pytorch as smp
import torch
import yaml

from seg import DERIVED, device
from seg.data import make_loaders
from seg.metrics import evaluate
from seg.model import build_model, forward
from seg.timing import log, timed


def run(cfg):
    """Learn from the train split; keep the epoch with best val mIoU as best.pt and return its path."""
    torch.manual_seed(cfg["seed"])
    dev, t = device(), cfg["train"]

    loaders = make_loaders(cfg)
    model = build_model(cfg).to(dev)
    loss_fn = make_loss(cfg["data"]["ignore_index"])
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=t["epochs"])
    out = make_run_dir(cfg)
    log(f"device {dev} | batches: " + ", ".join(f"{k} {len(v)}" for k, v in loaders.items()))

    best = -1.0
    for ep in range(1, t["epochs"] + 1):
        with timed(f"epoch {ep}"):
            loss = train_epoch(model, loaders["train"], loss_fn, opt, dev)  # learn: weights change
            cm = evaluate(model, loaders["val"], cfg, dev)                   # measure: weights unchanged
        sched.step()
        torch.save(model.state_dict(), out / "last.pt")
        if cm.miou() > best:
            best = cm.miou()
            torch.save(model.state_dict(), out / "best.pt")
        with open(out / "log.csv", "a", newline="") as f:
            csv.writer(f).writerow([ep, f"{loss:.4f}", f"{cm.miou():.4f}", f"{cm.acc():.4f}"])
        print(f"ep {ep:3d} | loss {loss:.4f} | val mIoU {cm.miou():.4f}")
    return out / "best.pt"


def train_epoch(model, loader, loss_fn, opt, dev):
    """One pass over every train image. Returns the mean loss."""
    model.train()
    amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler(enabled=amp)
    total = 0.0
    for x, y in loader:                          # x: images [B,3,H,W], y: masks [B,H,W]
        x, y = x.to(dev), y.to(dev)
        with torch.autocast(dev.type, enabled=amp):
            logits = forward(model, x)           # encoder -> decoder -> head, see seg/model.py
        loss = loss_fn(logits.float(), y)        # how wrong the prediction is vs the mask
        opt.zero_grad()
        scaler.scale(loss).backward()            # backprop: each weight's share of the loss
        scaler.step(opt)                         # nudge all weights to lower the loss
        scaler.update()
        total += loss.item()
    return total / max(len(loader), 1)


def make_loss(ign):
    """cross-entropy: per pixel, raise the correct class's score.
    dice: per class, make predicted area overlap the mask (helps small classes like fruit)."""
    ce = torch.nn.CrossEntropyLoss(ignore_index=ign)
    dice = smp.losses.DiceLoss("multiclass", ignore_index=ign)
    return lambda logits, y: ce(logits, y) + dice(logits, y)


def make_run_dir(cfg):
    """runs/<fruit>_<name>_<time>/ with config.yaml (reproduces the run) and the log.csv header."""
    out = Path("runs") / f"{cfg['fruit']}_{cfg['run_name']}_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True)
    (out / "config.yaml").write_text(yaml.safe_dump({k: v for k, v in cfg.items() if k not in DERIVED}, sort_keys=False))
    with open(out / "log.csv", "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "loss", "val_miou", "val_acc"])
    return out
