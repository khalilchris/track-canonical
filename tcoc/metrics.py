"""Evaluation metrics (manuscript Appendix "Evaluation Metrics"). Numpy only."""

from __future__ import annotations

from collections import defaultdict

import numpy as np


def tie_aware_recall(scores, positive: int, k: int = 1) -> float:
    """Expected R@k credit under random ordering of tied gallery items, Eq. (app-track-rk)."""
    scores = np.asarray(scores)
    higher, tied = int((scores > scores[positive]).sum()), int((scores == scores[positive]).sum())
    return min(1.0, (k - higher) / tied) if higher < k else 0.0


def code_metrics(query, gallery, positive: int) -> dict:
    """Retrieval and consistency of sign codes: query [B], gallery [K, B]."""
    query, gallery = np.asarray(query), np.asarray(gallery)
    hamming = (gallery != query).sum(1)
    return {"r1": tie_aware_recall(-hamming, positive), "exact": float(hamming[positive] == 0),
            "bitflip": hamming[positive] / len(query),
            "collision": float((np.delete(hamming, positive) == 0).any())}


def stability_satisfaction(a1, abar1, a2, abar2, delta=0.1, eps=0.05) -> float:
    """Fraction of frame logits a_v [n, B] whose hinge against the opposite aggregate is <= eps."""
    hinge = [delta + np.abs(a - opp).max(1) - np.abs(opp).min() for a, opp in ((a1, abar2), (a2, abar1))]
    return float((np.maximum(np.concatenate(hinge), 0) <= eps).mean())


def r2(target, pred) -> float:
    """Multivariate coefficient of determination, Eq. (app-r2)."""
    return float(1 - ((target - pred) ** 2).sum() / ((target - target.mean(0)) ** 2).sum())


def macro_average(rows: list[dict], group: str) -> dict:
    """Average within each group (video), then over groups."""
    by = defaultdict(list)
    for r in rows:
        by[r[group]].append(r)
    names = [k for k in rows[0] if k != group]
    return {k: float(np.mean([np.mean([r[k] for r in g]) for g in by.values()])) for k in names}


def average_jaccard(pred, pred_visible, gt, gt_visible, evaluate) -> float:
    """TAP-Vid AJ of one video. Points [N, T, 2] in pixels of a 256x256 frame; masks [N, T] bool."""
    dist = np.linalg.norm(pred - gt, axis=-1)
    out = []
    for thr in (1, 2, 4, 8, 16):
        close = dist < thr
        tp = (close & pred_visible & gt_visible & evaluate).sum()
        fp = (pred_visible & ~(close & gt_visible) & evaluate).sum()
        out.append(tp / max(1, (gt_visible & evaluate).sum() + fp))
    return float(np.mean(out))


def association_accuracy(pred_id, gt_id, iou, gt_count: dict) -> float:
    """HOTA AssA averaged over localization thresholds 0.05, ..., 0.95.

    One entry per predicted detection: its predicted identity, assigned ground-truth identity and IoU.
    gt_count: number of ground-truth detections of each identity.
    """
    pred_id, gt_id, iou = map(np.asarray, (pred_id, gt_id, iou))
    n_pred = {p: int((pred_id == p).sum()) for p in np.unique(pred_id)}
    scores = []
    for alpha in np.arange(0.05, 0.99, 0.05):
        pairs, tpa = np.unique(np.stack([pred_id, gt_id], 1)[iou >= alpha], axis=0, return_counts=True)
        a = [n / (n_pred[p] + gt_count[g] - n) for (p, g), n in zip(pairs, tpa)]
        scores.append(float(np.average(a, weights=tpa)) if len(tpa) else 0.0)
    return float(np.mean(scores))
