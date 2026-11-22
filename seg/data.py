import albumentations as A
import cv2
from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader, Dataset

from seg import store

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def get_splits(cfg):
    """{split: [(image, mask)]} from the `part` column of the fruit's sources.csv."""
    root = cfg["store"]
    out = {part: [] for part in store.PARTS}
    for r in store.read_sources(root):
        out[r["part"]].append((store.image_file(root, r), store.mask_file(root, r)))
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
            num_workers=t["workers"], pin_memory=True,
        )
        for n in store.PARTS
    }
