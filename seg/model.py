import segmentation_models_pytorch as smp
import torch


def build_model(cfg, ckpt=None):
    m = cfg["model"]
    model = smp.create_model(
        m["arch"], encoder_name=m["encoder"],
        encoder_weights=None if ckpt else m.get("weights"),
        classes=len(cfg["classes"]),
    )
    if ckpt:
        model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    return model
