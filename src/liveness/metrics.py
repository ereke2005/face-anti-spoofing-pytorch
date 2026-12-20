"""Presentation attack detection metrics (ISO/IEC 30107-3).

APCER: share of attack presentations wrongly accepted as real.
BPCER: share of bona fide (real) presentations wrongly rejected.
ACER = (APCER + BPCER) / 2  (equal to HTER at a fixed threshold).
EER  : operating point where APCER == BPCER.

Convention: label 1 = real, 0 = spoof; score = P(real); accepted if score >= thr.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def apcer_bpcer(labels, scores, thr: float) -> tuple[float, float]:
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    accepted = scores >= thr
    spoof, real = labels == 0, labels == 1
    apcer = float(accepted[spoof].mean()) if spoof.any() else float("nan")
    bpcer = float((~accepted[real]).mean()) if real.any() else float("nan")
    return apcer, bpcer


def eer_and_threshold(labels, scores) -> tuple[float, float]:
    """Return (EER, threshold). Needs both classes present."""
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    fpr, tpr, thr = roc_curve(labels, scores, pos_label=1)  # fpr = APCER, 1-tpr = BPCER
    fnr = 1.0 - tpr
    i = int(np.nanargmin(np.abs(fnr - fpr)))
    t = float(thr[i])
    if not np.isfinite(t):
        t = float(scores.max()) + 1e-6
    return float((fpr[i] + fnr[i]) / 2.0), t


def compute_metrics(labels, scores, thr: float) -> dict:
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    apcer, bpcer = apcer_bpcer(labels, scores, thr)
    eer, eer_thr = eer_and_threshold(labels, scores)
    both = len(np.unique(labels)) == 2
    return {
        "n": int(len(labels)),
        "threshold": float(thr),
        "auc": float(roc_auc_score(labels, scores)) if both else float("nan"),
        "eer": eer,
        "eer_threshold": eer_thr,
        "apcer": apcer,
        "bpcer": bpcer,
        "acer": float((apcer + bpcer) / 2.0),
        "accuracy": float(((scores >= thr).astype(int) == labels).mean()),
    }
