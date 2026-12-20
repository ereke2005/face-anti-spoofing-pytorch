"""Turn a video anti-spoofing dataset into cropped face images.

Input layout (arrange the raw videos yourself, following the official protocol
of the dataset so that SUBJECTS DO NOT OVERLAP between train / val / test):

    data_raw/{train,val,test}/{real,spoof}/*.avi|*.mp4|*.mov

    python scripts/extract_frames.py --input data_raw --output data --every 10 --max-per-video 30
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from liveness.face import crop_face  # noqa: E402

VIDEO_EXT = {".avi", ".mp4", ".mov", ".mkv"}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", default="data")
    ap.add_argument("--every", type=int, default=10, help="keep one frame out of N")
    ap.add_argument("--max-per-video", type=int, default=30)
    ap.add_argument("--keep-undetected", action="store_true", help="keep full frames when no face is found")
    a = ap.parse_args()

    inp, out = Path(a.input), Path(a.output)
    videos = [p for p in sorted(inp.rglob("*")) if p.suffix.lower() in VIDEO_EXT]
    if not videos:
        sys.exit(f"No videos found in {inp}")

    kept = skipped = 0
    for vid in tqdm(videos, desc="videos"):
        split, label = vid.relative_to(inp).parts[:2]
        folder = out / split / label
        folder.mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(str(vid))
        i = n = 0
        while n < a.max_per_video:
            ok, frame = cap.read()
            if not ok:
                break
            if i % a.every == 0:
                img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                face, box = crop_face(img)
                if box is None and not a.keep_undetected:
                    skipped += 1
                else:
                    face.save(folder / f"{vid.stem}_{i:05d}.jpg", quality=95)
                    kept += 1
                    n += 1
            i += 1
        cap.release()
    print(f"Saved {kept} face crops, skipped {skipped} frames without a detected face -> {out}")


if __name__ == "__main__":
    main()
