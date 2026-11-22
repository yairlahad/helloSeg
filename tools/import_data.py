"""Append one raw data drop to a fruit's data store (layout: seg/store.py).

    python3 -m tools.import_data SRC --fruit FRUIT --source NAME [--sub DIR] [--val REC ...] [--test REC ...]

SRC is a folder or a zip. A frame is a folder holding the image file and the mask file
(--image / --mask, exact names; other files are ignored). Its recording is the frame folder's
parent path relative to SRC/--sub.

Each image gets the next ID and one row in sources.csv. Recordings named in --val / --test
get that part, the rest are train. An image already in the store (same bytes) is skipped;
one already in a different part aborts before anything is written.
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


def store_hashes(root, rows):
    """{image hash: part} for every image already in the store."""
    return {sha(store.image_file(root, r).read_bytes()): r["part"] for r in rows}


def check_classes(data_root, rel, read, name):
    """All fruits share one classes.json; the drop's own, if any, must match it."""
    target = store.classes_path(data_root)
    found = json.loads(read(name)) if name in rel else None
    if not target.exists():
        if found is None:
            sys.exit(f"no {name} in the drop and no {target}")
        target.write_text(json.dumps(found, indent=2))
    elif found is not None and found != json.loads(target.read_text()):
        sys.exit(f"{name} differs from {target}")


def main():
    a = parse_args()
    root = store.root_of(a.root, a.fruit)
    root.mkdir(parents=True, exist_ok=True)
    rel, read = open_src(a.src, a.sub)
    check_classes(a.root, rel, read, a.classes)

    recs = find_frames(rel, a.image, a.mask)
    if not recs:
        sys.exit(f"no frame folders with {a.image} + {a.mask}")
    if missing := (set(a.val) | set(a.test)) - recs.keys():
        sys.exit(f"--val/--test recordings not found: {sorted(missing)}")
    if both := set(a.val) & set(a.test):
        sys.exit(f"recordings in both --val and --test: {sorted(both)}")

    rows = store.read_sources(root)
    next_id = max((int(r["id"]) for r in rows), default=0) + 1
    known = {(r["source"], r["recording"]) for r in rows}

    seen, todo = store_hashes(root, rows), []
    for rec, frames in recs.items():
        if (a.source, rec) in known:  # keeps its part, so a re-run needs no --val/--test
            print(f"skip {a.source}/{rec}: already imported")
            continue
        part, keep = ("test" if rec in a.test else "val" if rec in a.val else "train"), []
        for ip, mp in frames:
            h = sha(read(ip))
            if seen.get(h, part) != part:
                sys.exit(f"leak: {ip} is already in the {seen[h]} part of the store")
            if h not in seen:
                seen[h] = part
                keep.append((ip, mp))
        if keep:
            todo.append((rec, part, keep))
        else:
            print(f"skip {a.source}/{rec}: already in the store")

    for rec, part, keep in todo:
        imgs, masks = store.images_dir(root, part), store.masks_dir(root, part)
        imgs.mkdir(parents=True, exist_ok=True)
        masks.mkdir(parents=True, exist_ok=True)
        first = next_id
        for ip, mp in keep:
            s = store.stem(next_id)
            (imgs / f"{s}{PurePosixPath(ip).suffix.lower()}").write_bytes(read(ip))
            (masks / f"{s}.png").write_bytes(read(mp))
            rows.append({"id": next_id, "part": part, "source": a.source, "recording": rec, "frame": ip})
            next_id += 1
        store.write_sources(root, rows)
        print(f"{a.source}/{rec}: {len(keep)} frames -> {part}, ids {first}-{next_id - 1}")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("src", help="raw folder or zip")
    p.add_argument("--fruit", required=True, help="store = <root>/<fruit>")
    p.add_argument("--root", default="data")
    p.add_argument("--source", required=True, help="name of this drop")
    p.add_argument("--sub", help="folder inside src to import")
    p.add_argument("--image", default="original.png")
    p.add_argument("--mask", default="seg.png", help="class-id PNG")
    p.add_argument("--classes", default="classes.json", help="path inside src/sub")
    p.add_argument("--val", nargs="*", default=[], help="recordings that go to val")
    p.add_argument("--test", nargs="*", default=[], help="recordings that go to test")
    a = p.parse_args()
    if not a.mask.lower().endswith(".png"):
        p.error("--mask must be a PNG")
    return a


if __name__ == "__main__":
    main()
