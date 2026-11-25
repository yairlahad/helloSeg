import segmentation_models_pytorch as smp
import torch

from seg import device, runs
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
    out = runs.create(cfg)
    log(f"device {dev} | batches: " + ", ".join(f"{k} {len(v)}" for k, v in loaders.items()))

    best = -1.0
    for ep in range(1, t["epochs"] + 1):
        with timed(f"epoch {ep}"):
            loss = train_epoch(model, loaders["train"], loss_fn, opt, dev)  # learn: weights change
            cm = evaluate(model, loaders["val"], cfg, dev)                   # measure: weights unchanged
        sched.step()
        torch.save(model.state_dict(), runs.last_ckpt(out))
        if cm.miou() > best:
            best = cm.miou()
            torch.save(model.state_dict(), runs.best_ckpt(out))
        runs.add_metrics(out, ep, loss, cm.miou(), cm.acc())
        print(f"ep {ep:3d} | loss {loss:.4f} | val mIoU {cm.miou():.4f}")
    return runs.best_ckpt(out)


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

