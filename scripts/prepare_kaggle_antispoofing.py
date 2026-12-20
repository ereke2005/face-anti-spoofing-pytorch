"""Prepare the Kaggle "anti-spoofing" dataset for this repository.

The dataset ships a CSV (anti-spoofing.csv) with one column per capture type,
each cell being a relative file path:

    live_selfie, live_video              -> REAL  (bona fide)
    cut-out_printouts, printouts, replay -> SPOOF (attacks)

Output: data/{train,val,test}/{real,spoof}/*.jpg, face crops of a fixed size.

IMPORTANT: the split is done by PERSON, not by frame. File names look like
"<person-id>--<submission-id>__<phone>.ext"; everything before "--" is used as the
group id, so one person never appears in two splits. (Check the dataset page or its
metadata to confirm what this id represents.) A random frame-level split puts
near-identical frames of the same video in train and test and inflates the scores.

    python scripts/prepare_kaggle_antispoofing.py \
        --root /kaggle/input/anti-spoofing --output data
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
from PIL import Image, ImageOps
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from liveness.face import crop_face  # noqa: E402

REAL_COLS = ("live_selfie", "live_video")
SPOOF_COLS = ("cut-out_printouts", "printouts", "replay")
IMAGE_COLS = ("live_selfie",)
IMG_EXTS = [".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"]
VID_EXTS = [".mp4", ".mov", ".avi", ".mkv", ".MOV", ".MP4"]


def read_rows(csv_path: Path) -> list[tuple[str, str]]:
    """Return (column, relative_path) pairs, skipping empty cells."""
    for enc in ("utf-8", "latin1"):
        try:
            with open(csv_path, newline="", encoding=enc) as f:
                reader = csv.DictReader(f)
                cols = [c for c in (REAL_COLS + SPOOF_COLS) if c in (reader.fieldnames or [])]
                missing = set(REAL_COLS + SPOOF_COLS) - set(cols)
                if missing:
                    print(f"Warning: columns not found in CSV: {sorted(missing)}")
                return [(c, row[c].strip()) for row in reader for c in cols if row.get(c, "").strip()]
        except UnicodeDecodeError:
            continue
    raise RuntimeError(f"Cannot decode {csv_path}")


def resolve(root: Path, rel: str, col: str) -> Path | None:
    """Find the real file: the CSV sometimes has a wrong extension or '_' vs ' ' in folder names."""
    rel = rel.replace("\\", "/")
    variants = {rel, rel.replace("cut-out printouts", "cut-out_printouts"),
                rel.replace("cut-out_printouts", "cut-out printouts")}
    wanted = IMG_EXTS if col in IMAGE_COLS else VID_EXTS
    for v in variants:
        p = Path(v)
        for ext in dict.fromkeys([p.suffix, *wanted]):
            q = root / p.with_suffix(ext)
            if q.exists():
                return q
    return None


def group_id(rel: str) -> str:
    return Path(rel.replace("\\", "/")).name.split("--")[0]


def split_groups(groups: list[str], val_frac: float, test_frac: float, seed: int) -> dict[str, str]:
    groups = sorted(set(groups))
    random.Random(seed).shuffle(groups)
    n_test = max(1, round(len(groups) * test_frac))
    n_val = max(1, round(len(groups) * val_frac))
    out = {}
    for i, g in enumerate(groups):
        out[g] = "test" if i < n_test else "val" if i < n_test + n_val else "train"
    return out


def iter_frames(path: Path, is_image: bool, every: int, max_n: int):
    if is_image:
        yield 0, ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        return
    cap = cv2.VideoCapture(str(path))
    i = n = 0
    while n < max_n:
        ok, frame = cap.read()
        if not ok:
            break
        if i % every == 0:
            yield i, Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            n += 1
        i += 1
    cap.release()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="dataset folder containing the CSV and the sub-folders")
    ap.add_argument("--csv", default=None, help="default: <root>/anti-spoofing.csv")
    ap.add_argument("--output", default="data")
    ap.add_argument("--every", type=int, default=10, help="keep one video frame out of N")
    ap.add_argument("--max-per-video", type=int, default=20)
    ap.add_argument("--size", type=int, default=256, help="all crops are resized to SIZE x SIZE")
    ap.add_argument("--val-frac", type=float, default=0.15, help="share of PEOPLE in validation")
    ap.add_argument("--test-frac", type=float, default=0.15, help="share of PEOPLE in test")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--exclude-selfies", action="store_true",
                    help="drop live_selfie photos (real class then comes from video frames only, like the attacks)")
    ap.add_argument("--keep-undetected", action="store_true", help="keep the full frame when no face is found")
    a = ap.parse_args(argv)

    root, out = Path(a.root), Path(a.output)
    csv_path = Path(a.csv) if a.csv else root / "anti-spoofing.csv"
    rows = read_rows(csv_path)
    if a.exclude_selfies:
        rows = [r for r in rows if r[0] != "live_selfie"]

    items, missing = [], Counter()
    for col, rel in rows:
        p = resolve(root, rel, col)
        if p is None:
            missing[col] += 1
        else:
            items.append((col, rel, p))
    if not items:
        sys.exit("No file from the CSV could be found. Check --root.")
    if missing:
        print(f"Warning: files listed in the CSV but not found: {dict(missing)}")

    assignment = split_groups([group_id(rel) for _, rel, _ in items], a.val_frac, a.test_frac, a.seed)
    counts = defaultdict(Counter)
    skipped = Counter()
    for k, (col, rel, path) in enumerate(tqdm(items, desc="files")):
        g = group_id(rel)
        split = assignment[g]
        label = "real" if col in REAL_COLS else "spoof"
        folder = out / split / label
        folder.mkdir(parents=True, exist_ok=True)
        try:
            for i, img in iter_frames(path, col in IMAGE_COLS, a.every, a.max_per_video):
                face, box = crop_face(img)
                if box is None and not a.keep_undetected:
                    skipped[col + ":no_face"] += 1
                    continue
                face = face.resize((a.size, a.size), Image.LANCZOS)
                face.save(folder / f"{col}__{g}__{k:05d}_{i:05d}.jpg", quality=95)
                counts[f"{split}/{label}"][col] += 1
        except Exception as e:  # unreadable file (e.g. broken file name encoding)
            skipped[col + ":unreadable"] += 1
            print(f"Skipped {path.name!r}: {e}")

    summary = {
        "people_per_split": dict(Counter(assignment.values())),
        "images": {k: {"total": sum(v.values()), **v} for k, v in sorted(counts.items())},
        "skipped": dict(skipped),
        "missing_in_csv": dict(missing),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    for s in ("train", "val", "test"):
        for lab in ("real", "spoof"):
            if sum(counts[f"{s}/{lab}"].values()) == 0:
                print(f"WARNING: split '{s}' has no '{lab}' image. Adjust --val-frac/--test-frac or the seed.")


if __name__ == "__main__":
    main()
