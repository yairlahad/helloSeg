from pathlib import Path

import albumentations as A
import cv2
from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader, Dataset

from seg import store

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
SPLITS = ["train", "val", "test"]


def _files(d):
    return {p.stem: p for p in Path(d).iterdir() if p.suffix.lower() in EXTS} if Path(d).is_dir() else {}


def get_splits(cfg):
    """{split: [(image, mask)]}: train/val = the config's recordings from the pool, test = all of test/."""
    root, split = cfg["data"]["root"], cfg["data"]["split"]
    if both := set(split["train"]) & set(split["val"]):
        raise SystemExit(f"recordings in both train and val: {sorted(both)}")
    rows = {store.recording_key(r): r for r in store.read_sources(root)}
    imgs, masks = _files(store.images_dir(root, "pool")), _files(store.masks_dir(root, "pool"))

    out = {}
    for name in ("train", "val"):
        out[name] = []
        for rec in split[name]:
            if rec not in rows:
                raise SystemExit(f"{name}: unknown recording {rec} (see {store.sources_path(root)})")
            stems = [store.stem(i) for i in store.ids(rows[rec])]
            if stems[0] not in imgs:
                raise SystemExit(f"{name}: {rec} is not in the train/val pool (test recording?)")
            out[name] += [(imgs[s], masks[s]) for s in stems]

    t_imgs, t_masks = _files(store.images_dir(root, "test")), _files(store.masks_dir(root, "test"))
    out["test"] = [(t_imgs[s], t_masks[s]) for s in sorted(t_imgs)]
    return out


def transforms(cfg, train):
    h, w = cfg["data"]["size"]
    aug = [A.HorizontalFlip(), A.RandomBrightnessContrast(p=0.3)] if train else []
    return A.Compose([A.Resize(h, w), *aug, A.Normalize(), ToTensorV2()])


def read_image(path):
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


def read_mask(path):
    m = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    return m[..., 0] if m.ndim == 3 else m


class SegDataset(Dataset):
    def __init__(self, items, tf):
        self.items, self.tf = items, tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        ip, mp = self.items[i]
        out = self.tf(image=read_image(ip), mask=read_mask(mp))
        return out["image"], out["mask"].long()


def make_loaders(cfg):
    splits, t = get_splits(cfg), cfg["train"]
    return {
        n: DataLoader(
            SegDataset(splits[n], transforms(cfg, n == "train")),
            batch_size=t["batch_size"], shuffle=n == "train", drop_last=n == "train",
            num_workers=t.get("workers", 4), pin_memory=True,
        )
        for n in SPLITS
    }
