"""Data store schema: the one definition of its layout, files and fields.

One store per fruit, fully separate (own IDs, split): <root> = <data root>/<fruit>.
The config's `fruit` picks the store; a model never sees another fruit. Classes are shared:

    <data root>/classes.json        {"0": "background", ...}, same for every fruit
    <root>/sources.csv              one row per image, columns = SOURCE_FIELDS
    <root>/images/<id>.<ext>        train + val images
    <root>/masks/<id>.png           class id per pixel
    <root>/test/images, test/masks  fixed test set, never read in training

`part` (train / val / test) is the split, set per recording. Train and val share one folder,
so moving a recording between them is a sources.csv edit; test is kept apart on disk.
IDs are sequential. `frame` is the image's original path inside its drop.
"""
import csv
import json
from pathlib import Path

SOURCE_FIELDS = ["id", "part", "source", "recording", "frame", "date", "drone"]
PARTS = {"train": ".", "val": ".", "test": "test"}


def root_of(data_root, fruit):
    return Path(data_root) / fruit


def stem(i):
    return f"{i:06d}"


def images_dir(root, part):
    return Path(root) / PARTS[part] / "images"


def masks_dir(root, part):
    return Path(root) / PARTS[part] / "masks"


def image_file(root, row):
    """The image of a sources.csv row (any extension)."""
    return next(images_dir(root, row["part"]).glob(f"{stem(int(row['id']))}.*"))


def mask_file(root, row):
    return masks_dir(root, row["part"]) / f"{stem(int(row['id']))}.png"


def classes_path(data_root):
    return Path(data_root) / "classes.json"


def read_classes(data_root):
    """Class names, list index = class id."""
    names = json.loads(classes_path(data_root).read_text())
    return [names[str(i)] for i in range(len(names))]


def sources_path(root):
    return Path(root) / "sources.csv"


def read_sources(root):
    p = sources_path(root)
    return list(csv.DictReader(p.open())) if p.exists() else []


def write_sources(root, rows):
    with sources_path(root).open("w", newline="") as f:
        w = csv.DictWriter(f, SOURCE_FIELDS)
        w.writeheader()
        w.writerows(rows)


def source_of(root, i):
    """The sources.csv row of image id i."""
    return next((r for r in read_sources(root) if int(r["id"]) == int(i)), None)
