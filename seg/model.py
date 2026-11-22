import segmentation_models_pytorch as smp
import torch


def build_model(cfg, ckpt=None):
    m = cfg["model"]
    model = smp.create_model(
        m["arch"], encoder_name=m["encoder"],
        encoder_weights=None if ckpt else m["weights"],
        classes=len(cfg["classes"]),
    )
    if ckpt:
        model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    return model


def forward(model, x):
    """Same as model(x), with the three parts spelled out. x: [B, 3, H, W] -> logits [B, classes, H, W]."""
    # encoder (e.g. resnet34): shrinks the image step by step, learning "what is here".
    # returns the input plus one feature map per stage (resnet34):
    # [B,3,H,W], [B,64,H/2,W/2], [B,64,H/4,W/4], [B,128,H/8,W/8], [B,256,H/16,W/16], [B,512,H/32,W/32]
    features = model.encoder(x)
    # decoder (e.g. U-Net): grows back to full size, using the earlier, sharper maps to recover "where"
    d = model.decoder(features)
    # head: a 3x3 conv turning each pixel's features into one score per class
    return model.segmentation_head(d)
