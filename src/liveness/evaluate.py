"""Evaluate a checkpoint on the test split.

The decision threshold is the one chosen on the validation set (EER point) and
stored in the checkpoint. The test-set EER is also reported, but it uses an
"oracle" threshold and must not be presented as a deployable result.

    python -m liveness.evaluate --data-dir data --ckpt runs/resnet18/best.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import roc_curve
from torch.utils.data import DataLoader

from .data import LivenessDataset, build_transforms
from .inference import load_checkpoint
from .metrics import compute_metrics
from .train import score_loader


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--threshold", type=float, default=None, help="override the stored val threshold")
    p.add_argument("--out-dir", default=None, help="default: folder of the checkpoint")
    a = p.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_checkpoint(a.ckpt, device)
    thr = a.threshold if a.threshold is not None else ckpt["threshold"]
    out = Path(a.out_dir) if a.out_dir else Path(a.ckpt).parent
    out.mkdir(parents=True, exist_ok=True)

    ds = LivenessDataset(a.data_dir, a.split, build_transforms(ckpt["img_size"], train=False))
    loader = DataLoader(ds, batch_size=a.batch_size, shuffle=False, num_workers=a.num_workers)
    labels, scores = score_loader(model, loader, device)
    m = compute_metrics(labels, scores, thr)
    (out / f"metrics_{a.split}.json").write_text(json.dumps(m, indent=2))
    print(json.dumps(m, indent=2))

    # ROC curve (APCER vs BPCER)
    fpr, tpr, _ = roc_curve(labels, scores, pos_label=1)
    plt.figure(figsize=(4.5, 4.5))
    plt.plot(fpr, 1 - tpr, label=f"AUC={m['auc']:.3f}")
    plt.plot([0, 1], [0, 1], "k--", lw=0.8)
    plt.xlabel("APCER (attacks accepted)")
    plt.ylabel("BPCER (real rejected)")
    plt.title(f"Error trade-off ({a.split})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / f"roc_{a.split}.png", dpi=150)
    plt.close()

    # Score distribution
    plt.figure(figsize=(5.5, 3.5))
    plt.hist(scores[labels == 0], bins=30, alpha=0.6, label="spoof")
    plt.hist(scores[labels == 1], bins=30, alpha=0.6, label="real")
    plt.axvline(thr, color="k", ls="--", label="threshold")
    plt.xlabel("P(real)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / f"scores_{a.split}.png", dpi=150)
    plt.close()

    # Confusion matrix at the chosen threshold
    pred = (scores >= thr).astype(int)
    cm = np.array([[((labels == i) & (pred == j)).sum() for j in (0, 1)] for i in (0, 1)])
    plt.figure(figsize=(3.8, 3.4))
    plt.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            plt.text(j, i, int(cm[i, j]), ha="center", va="center")
    plt.xticks([0, 1], ["pred spoof", "pred real"])
    plt.yticks([0, 1], ["true spoof", "true real"])
    plt.tight_layout()
    plt.savefig(out / f"confusion_{a.split}.png", dpi=150)
    plt.close()
    print(f"Figures saved in {out}")


if __name__ == "__main__":
    main()
