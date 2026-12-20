"""Train a binary real-vs-spoof classifier.

    python -m liveness.train --data-dir data --out-dir runs/resnet18
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .data import LivenessDataset, build_transforms
from .metrics import compute_metrics, eer_and_threshold
from .model import SUPPORTED, build_model


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def score_loader(model, loader, device):
    """Return (labels, P(real)) for a whole loader."""
    model.eval()
    labels, scores = [], []
    for x, y in loader:
        logits = model(x.to(device)).squeeze(1)
        scores.append(torch.sigmoid(logits).cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(labels), np.concatenate(scores)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out-dir", default="runs/exp")
    p.add_argument("--model", default="resnet18", choices=SUPPORTED)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--patience", type=int, default=5, help="early stopping on val EER")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-pretrained", action="store_true", help="random init (offline / tests)")
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    set_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    train_ds = LivenessDataset(a.data_dir, "train", build_transforms(a.img_size, train=True))
    val_ds = LivenessDataset(a.data_dir, "val", build_transforms(a.img_size, train=False))
    kw = dict(num_workers=a.num_workers, pin_memory=device.type == "cuda")
    train_loader = DataLoader(train_ds, batch_size=a.batch_size, shuffle=True, drop_last=len(train_ds) > a.batch_size, **kw)
    val_loader = DataLoader(val_ds, batch_size=a.batch_size, shuffle=False, **kw)

    counts = train_ds.class_counts()
    print(f"device={device} | train={counts} | val={val_ds.class_counts()}")
    # Attacks usually outnumber real samples: re-weight the positive (real) class.
    pos_weight = torch.tensor([counts["spoof"] / max(counts["real"], 1)], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    model = build_model(a.model, pretrained=not a.no_pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=a.epochs)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history, best_eer, bad_epochs = [], float("inf"), 0
    for epoch in range(1, a.epochs + 1):
        model.train()
        t0, running, seen = time.time(), 0.0, 0
        for x, y in tqdm(train_loader, desc=f"epoch {epoch}/{a.epochs}", leave=False):
            x, y = x.to(device), y.float().to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                loss = criterion(model(x).squeeze(1), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running += loss.item() * len(y)
            seen += len(y)
        scheduler.step()

        labels, scores = score_loader(model, val_loader, device)
        val_eer, val_thr = eer_and_threshold(labels, scores)
        m = compute_metrics(labels, scores, val_thr)
        row = {"epoch": epoch, "train_loss": running / seen, "val_auc": m["auc"], "val_eer": val_eer,
               "val_acer": m["acer"], "seconds": round(time.time() - t0, 1)}
        history.append(row)
        print(json.dumps(row))

        if val_eer < best_eer:
            best_eer, bad_epochs = val_eer, 0
            torch.save({"model_state": model.state_dict(), "model_name": a.model, "img_size": a.img_size,
                        "threshold": float(val_thr), "val_metrics": m, "epoch": epoch}, out / "best.pt")
        else:
            bad_epochs += 1
            if bad_epochs >= a.patience:
                print(f"Early stopping at epoch {epoch}.")
                break

    (out / "history.json").write_text(json.dumps(history, indent=2))
    (out / "config.json").write_text(json.dumps(vars(a), indent=2))
    print(f"Best val EER: {best_eer:.4f} | checkpoint: {out / 'best.pt'}")


if __name__ == "__main__":
    main()
