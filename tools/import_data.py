"""Append one raw data drop to the data store (layout: seg/store.py).

    python3 -m tools.import_data SRC --root data --source NAME [--sub DIR] [--test REC ...]

SRC is a folder or a zip. A frame is a folder holding the image file and the mask file
(--image / --mask, exact names; other files are ignored). Its recording is the frame folder's
parent path relative to SRC/--sub.

Each recording gets the next contiguous IDs and one row in sources.csv. Recordings named in
--test go to test/, the rest to the train/val pool. An image already in the store (same bytes)
is skipped; one already on the other side (pool vs test) aborts before anything is written.
"""
import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path, PurePosixPath

from seg import store


def open_src(src, sub):
    """({relative path: location}, read(relative path) -> bytes) for the files under src/sub."""
    sub = PurePosixPath(sub or ".")
    if zipfile.is_zipfile(src):
        z = zipfile.ZipFile(src)
        rel = {PurePosixPath(n).relative_to(sub).as_posix(): n for n in z.namelist()
               if not n.endswith("/") and PurePosixPath(n).is_relative_to(sub)}
        return rel, lambda r: z.read(rel[r])
    base = Path(src) / sub
    rel = {p.relative_to(base).as_posix(): p for p in base.rglob("*") if p.is_file()}
    return rel, lambda r: rel[r].read_bytes()


def find_frames(rel, image, mask):
    """{recording: [(image path, mask path)]} in sorted order."""
    recs = {}
    for r in sorted(rel):
        p = PurePosixPath(r)
        m = p.with_name(mask).as_posix()
        if p.name == image and m in rel and p.parent.parent != PurePosixPath("."):
            recs.setdefault(p.parent.parent.as_posix(), []).append((r, m))
    return recs


def sha(b):
    return hashlib.sha1(b).hexdigest()


def store_hashes(root):
    """{image hash: part} for every image already in the store."""
    return {sha(p.read_bytes()): part for part in store.PARTS
            if store.images_dir(root, part).is_dir() for p in store.images_dir(root, part).iterdir()}


def check_classes(root, rel, read, name):
    """The store has one classes.json; the drop's own must match it."""
    target = store.classes_path(root)
    found = json.loads(read(name)) if name in rel else None
    if target.exists():
        if found is not None and found != json.loads(target.read_text()):
            sys.exit(f"{name} differs from {target}")
    elif found is None:
        sys.exit(f"no {name} in the drop and no {target}")
    else:
        target.write_text(json.dumps(found, indent=2))


def main():
    a = parse_args()
    root = Path(a.root)
    root.mkdir(parents=True, exist_ok=True)
    rel, read = open_src(a.src, a.sub)
    check_classes(root, rel, read, a.classes)

    recs = find_frames(rel, a.image, a.mask)
    if not recs:
        sys.exit(f"no frame folders with {a.image} + {a.mask}")
    if missing := set(a.test) - recs.keys():
        sys.exit(f"--test recordings not found: {sorted(missing)}")

    rows = store.read_sources(root)
    known = {store.recording_key(r) for r in rows}
    next_id = max((int(r["last_id"]) for r in rows), default=0) + 1

    seen, todo = store_hashes(root), []
    for rec, frames in recs.items():
        if f"{a.source}/{rec}" in known:
            print(f"skip {a.source}/{rec}: already imported")
            continue
        part, keep = ("test" if rec in a.test else "pool"), []
        for ip, mp in frames:
            h = sha(read(ip))
            if seen.get(h, part) != part:
                sys.exit(f"leak: {ip} is already in the {seen[h]} part of the store")
            if h not in seen:
                seen[h] = part
                keep.append((ip, mp))
        if keep:
            todo.append((rec, part, keep))

    for rec, part, keep in todo:
        imgs, masks = store.images_dir(root, part), store.masks_dir(root, part)
        imgs.mkdir(parents=True, exist_ok=True)
        masks.mkdir(parents=True, exist_ok=True)
        first = next_id
        for ip, mp in keep:
            s = store.stem(next_id)
            (imgs / f"{s}{PurePosixPath(ip).suffix.lower()}").write_bytes(read(ip))
            (masks / f"{s}.png").write_bytes(read(mp))
            next_id += 1
        store.append_sources(root, [{"source": a.source, "recording": rec, "first_id": first, "last_id": next_id - 1}])
        print(f"{a.source}/{rec}: {len(keep)} frames -> {part}, ids {first}-{next_id - 1}")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("src", help="raw folder or zip")
    p.add_argument("--root", required=True, help="data store")
    p.add_argument("--source", required=True, help="name of this drop")
    p.add_argument("--sub", help="folder inside src to import")
    p.add_argument("--image", default="original.png")
    p.add_argument("--mask", default="seg.png", help="class-id PNG")
    p.add_argument("--classes", default="classes.json", help="path inside src/sub")
    p.add_argument("--test", nargs="*", default=[], help="recordings that go to test/")
    a = p.parse_args()
    if not a.mask.lower().endswith(".png"):
        p.error("--mask must be a PNG")
    return a


if __name__ == "__main__":
    main()
