import torch
import yaml

from seg import store


def load_cfg(path):
    """Config plus cfg["classes"] from the data store (not set in the config itself)."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg["classes"] = store.read_classes(cfg["data"]["root"])
    return cfg


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
