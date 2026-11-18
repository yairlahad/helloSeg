"""Data store schema: the one definition of its layout, files and fields.

    <root>/classes.json             {"0": "background", ...}
    <root>/sources.csv              one row per recording, columns = SOURCE_FIELDS
    <root>/images/<id>.<ext>        train/val pool
    <root>/masks/<id>.png           class id per pixel
    <root>/test/images, test/masks  fixed test set, never read in training

IDs are sequential; a recording owns the contiguous range [first_id, last_id].
"""
import csv
import json
from pathlib import Path

SOURCE_FIELDS = ["source", "recording", "first_id", "last_id", "date", "drone"]
PARTS = {"pool": ".", "test": "test"}


def stem(i):
    return f"{i:06d}"


def images_dir(root, part):
    return Path(root) / PARTS[part] / "images"


def masks_dir(root, part):
    return Path(root) / PARTS[part] / "masks"


def classes_path(root):
    return Path(root) / "classes.json"


def read_classes(root):
    """Class names, list index = class id."""
    names = json.loads(classes_path(root).read_text())
    return [names[str(i)] for i in range(len(names))]


def sources_path(root):
    return Path(root) / "sources.csv"


def read_sources(root):
    p = sources_path(root)
    return list(csv.DictReader(p.open())) if p.exists() else []


def append_sources(root, rows):
    p = sources_path(root)
    new = not p.exists()
    with p.open("a", newline="") as f:
        w = csv.DictWriter(f, SOURCE_FIELDS)
        if new:
            w.writeheader()
        w.writerows(rows)


def recording_key(row):
    return f"{row['source']}/{row['recording']}"


def ids(row):
    return range(int(row["first_id"]), int(row["last_id"]) + 1)
