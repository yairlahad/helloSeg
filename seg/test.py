from seg import device
from seg.data import make_loaders
from seg.metrics import evaluate
from seg.model import build_model


def run(cfg, ckpt, split="test"):
    """Score a checkpoint against the masks of a split: per-class IoU, mIoU, pixel accuracy."""
    dev = device()
    model = build_model(cfg, ckpt).to(dev)
    cm = evaluate(model, make_loaders(cfg)[split], len(cfg["classes"]),
                  cfg["data"].get("ignore_index", 255), dev)
    for name, iou in zip(cfg["classes"], cm.iou().tolist()):
        print(f"{name:20s} IoU {iou:.4f}")
    print(f"{'mIoU':20s}     {cm.miou():.4f}\n{'pixel acc':20s}     {cm.acc():.4f}")
    return cm
