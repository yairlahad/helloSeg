import csv
import time
from pathlib import Path

import segmentation_models_pytorch as smp
import torch
import yaml

from seg import device
from seg.data import make_loaders
from seg.metrics import evaluate
from seg.model import build_model
from seg.timing import log, timed


def run(cfg):
    """Learn from the train split; keep the epoch with best val mIoU as best.pt and return its path."""
    torch.manual_seed(cfg.get("seed", 42))
    dev, t = device(), cfg["train"]
    n_cls, ign = len(cfg["classes"]), cfg["data"].get("ignore_index", 255)

    loaders = make_loaders(cfg)
    log(f"device {dev} | batches: " + ", ".join(f"{k} {len(v)}" for k, v in loaders.items()))
    with timed("build model"):
        model = build_model(cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=t["epochs"])
    ce = torch.nn.CrossEntropyLoss(ignore_index=ign)
    dice = smp.losses.DiceLoss("multiclass", ignore_index=ign)
    amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler(enabled=amp)

    # one folder per run; its config.yaml reproduces it (classes come from the data store)
    out = Path("runs") / f"{cfg['run_name']}_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True)
    saved = {k: v for k, v in cfg.items() if k != "classes"}
    (out / "config.yaml").write_text(yaml.safe_dump(saved, sort_keys=False))
    log_f = open(out / "log.csv", "w", newline="")
    csv_log = csv.writer(log_f)
    csv_log.writerow(["epoch", "loss", "val_miou", "val_acc"])

    best = -1.0
    for ep in range(1, t["epochs"] + 1):
        model.train()
        total = 0.0
        with timed(f"epoch {ep} train"):
            for x, y in loaders["train"]:
                x, y = x.to(dev), y.to(dev)
                with torch.autocast(dev.type, enabled=amp):
                    logits = model(x)
                loss = ce(logits.float(), y) + dice(logits.float(), y)
                opt.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                total += loss.item()
        sched.step()

        with timed(f"epoch {ep} val"):
            cm = evaluate(model, loaders["val"], n_cls, ign, dev)
        loss, miou = total / max(len(loaders["train"]), 1), cm.miou()
        csv_log.writerow([ep, f"{loss:.4f}", f"{miou:.4f}", f"{cm.acc():.4f}"])
        log_f.flush()
        torch.save(model.state_dict(), out / "last.pt")
        if miou > best:
            best = miou
            torch.save(model.state_dict(), out / "best.pt")
        print(f"ep {ep:3d} | loss {loss:.4f} | val mIoU {miou:.4f} | best {best:.4f}")
    log_f.close()
    return out / "best.pt"
