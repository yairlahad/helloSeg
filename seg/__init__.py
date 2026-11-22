import torch
import yaml

from seg import store


def load_cfg(path):
    """Config plus what follows from it: cfg["store"] (the fruit's store) and cfg["classes"]."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg["store"] = store.root_of(cfg["data"]["root"], cfg["fruit"])
    cfg["classes"] = store.read_classes(cfg["data"]["root"])
    return cfg


DERIVED = ("store", "classes")


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
