"""Sanity check: split sizes, image/mask size match, mask values, class pixel histogram."""
import numpy as np

from seg.data import get_splits, read_image, read_mask


def run(cfg):
    d, classes = cfg["data"], cfg["classes"]
    splits = get_splits(cfg)
    print("splits:", {k: len(v) for k, v in splits.items()})

    counts, bad = np.zeros(256, np.int64), []
    for pairs in splits.values():
        for ip, mp in pairs:
            m = read_mask(mp)
            if read_image(ip).shape[:2] != m.shape[:2]:
                bad.append(f"{ip.stem}: size mismatch")
            counts += np.bincount(m.ravel().astype(np.int64), minlength=256)[:256]

    total = counts.sum()
    print("\nclass pixel share:")
    for v in np.nonzero(counts)[0]:
        name = classes[v] if v < len(classes) else ("ignore" if v == d.get("ignore_index", 255) else "!! UNKNOWN")
        print(f"  {v:3d} {name:20s} {counts[v] / total:7.2%}")
    for b in bad:
        print("  " + b)
