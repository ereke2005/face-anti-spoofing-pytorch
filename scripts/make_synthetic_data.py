"""Generate a tiny SYNTHETIC real/spoof dataset to smoke-test the pipeline.

This is NOT a face dataset and results on it mean nothing scientifically. It only
checks that data loading, training, evaluation and Grad-CAM run end to end.
"real" = sharp noisy texture, "spoof" = blurred, tinted, with a moire pattern.

    python scripts/make_synthetic_data.py --out data_synth --n 40
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def _base(rng: np.random.Generator, size: int) -> Image.Image:
    yy, xx = np.mgrid[0:size, 0:size] / size
    img = np.stack([xx * rng.uniform(0.4, 1), yy * rng.uniform(0.4, 1), (xx + yy) / 2], -1) * 255
    im = Image.fromarray(img.astype(np.uint8))
    d = ImageDraw.Draw(im)
    c, r = size // 2, int(size * rng.uniform(0.25, 0.35))
    d.ellipse([c - r, c - r, c + r, c + r], fill=tuple(int(v) for v in rng.integers(120, 220, 3)))
    return im


def make_image(rng: np.random.Generator, label: str, size: int = 96) -> Image.Image:
    im = _base(rng, size)
    if label == "real":
        arr = np.asarray(im).astype(np.float32) + rng.normal(0, 12, (size, size, 3))
    else:
        im = im.filter(ImageFilter.GaussianBlur(1.5))
        arr = np.asarray(im).astype(np.float32)
        yy, xx = np.mgrid[0:size, 0:size]
        arr += 18 * np.sin(2 * np.pi * (xx + yy) / rng.uniform(3, 6))[..., None]
        arr[..., 0] *= 1.08
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def generate(out: str | Path, n: int = 40, seed: int = 0, size: int = 96) -> None:
    rng = np.random.default_rng(seed)
    for split, k in (("train", n), ("val", max(n // 4, 8)), ("test", max(n // 4, 8))):
        for label in ("real", "spoof"):
            folder = Path(out) / split / label
            folder.mkdir(parents=True, exist_ok=True)
            for i in range(k):
                make_image(rng, label, size).save(folder / f"{i:04d}.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data_synth")
    ap.add_argument("--n", type=int, default=40, help="train images per class")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    generate(a.out, a.n, a.seed)
    print(f"Synthetic data written to {a.out}")
