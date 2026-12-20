"""Dataset and transforms.

Expected folder layout (one image per file, faces already cropped)::

    data/
      train/{real,spoof}/*.jpg
      val/{real,spoof}/*.jpg
      test/{real,spoof}/*.jpg

Label convention used everywhere in this repo:
    spoof (attack) = 0, real (bona fide) = 1. The model score is P(real).
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

CLASS_TO_IDX = {"spoof": 0, "real": 1}
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transforms(img_size: int = 224, train: bool = False) -> Callable:
    """Image transforms.

    Augmentation is deliberately mild: blur, heavy JPEG artefacts or strong
    resizing would destroy the texture cues (moire, print dots, screen
    reflections) that the network needs to separate real faces from attacks.
    """
    norm = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    if train:
        return T.Compose(
            [
                T.RandomResizedCrop(img_size, scale=(0.85, 1.0), ratio=(0.95, 1.05)),
                T.RandomHorizontalFlip(),
                T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
                T.ToTensor(),
                norm,
            ]
        )
    return T.Compose([T.Resize((img_size, img_size)), T.ToTensor(), norm])


class LivenessDataset(Dataset):
    def __init__(self, root: str | Path, split: str, transform: Optional[Callable] = None):
        self.root = Path(root) / split
        self.transform = transform
        self.samples: list[tuple[Path, int]] = []
        for cls, idx in CLASS_TO_IDX.items():
            folder = self.root / cls
            if not folder.is_dir():
                raise FileNotFoundError(f"Missing folder: {folder}")
            for p in sorted(folder.rglob("*")):
                if p.suffix.lower() in IMG_EXT:
                    self.samples.append((p, idx))
        if not self.samples:
            raise RuntimeError(f"No images found under {self.root}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int):
        path, label = self.samples[i]
        img = Image.open(path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, label

    def class_counts(self) -> dict[str, int]:
        counts = {k: 0 for k in CLASS_TO_IDX}
        inv = {v: k for k, v in CLASS_TO_IDX.items()}
        for _, y in self.samples:
            counts[inv[y]] += 1
        return counts
