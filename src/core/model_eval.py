"""Model değerlendirme metrikleri (sınıflandırma, segmentasyon, AP)."""

from __future__ import annotations

from typing import Sequence

import numpy as np


def confusion_matrix(y_true: Sequence[int], y_pred: Sequence[int], num_classes: int) -> np.ndarray:
    """Satırlar gerçek, sütunlar tahmin sınıfı olan karışıklık matrisi."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    cm = np.zeros((num_classes, num_classes), dtype=int)
    if yt.size:
        np.add.at(cm, (yt, yp), 1)
    return cm


def classification_metrics(
    y_true: Sequence[int], y_pred: Sequence[int], num_classes: int
) -> dict:
    cm = confusion_matrix(y_true, y_pred, num_classes)
    total = int(cm.sum())
    per_class = []
    for i in range(num_classes):
        tp = float(cm[i, i])
        fp = float(cm[:, i].sum() - cm[i, i])
        fn = float(cm[i, :].sum() - cm[i, i])
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        per_class.append(
            {
                "index": i,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": int(cm[i, :].sum()),
            }
        )
    supports = np.array([c["support"] for c in per_class], dtype=float)
    precision = np.array([c["precision"] for c in per_class])
    recall = np.array([c["recall"] for c in per_class])
    f1 = np.array([c["f1"] for c in per_class])
    accuracy = float(np.trace(cm) / total) if total else 0.0
    wsum = supports.sum()
    weighted = lambda values: float((values * supports).sum() / wsum) if wsum else 0.0
    return {
        "accuracy": accuracy,
        "per_class": per_class,
        "macro_precision": float(precision.mean()) if num_classes else 0.0,
        "macro_recall": float(recall.mean()) if num_classes else 0.0,
        "macro_f1": float(f1.mean()) if num_classes else 0.0,
        "weighted_precision": weighted(precision),
        "weighted_recall": weighted(recall),
        "weighted_f1": weighted(f1),
        "confusion_matrix": cm,
    }


def _to_xyxy(boxes: np.ndarray) -> np.ndarray:
    arr = np.asarray(boxes, dtype=float).reshape(-1, 4)
    return arr.copy()


def box_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    a = _to_xyxy(boxes_a)
    b = _to_xyxy(boxes_b)
    if a.size == 0 or b.size == 0:
        return np.zeros((len(a), len(b)), dtype=float)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = np.clip(a[:, 2] - a[:, 0], 0, None) * np.clip(a[:, 3] - a[:, 1], 0, None)
    area_b = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def mask_iou_matrix(masks_a: Sequence[np.ndarray], masks_b: Sequence[np.ndarray]) -> np.ndarray:
    if len(masks_a) == 0 or len(masks_b) == 0:
        return np.zeros((len(masks_a), len(masks_b)), dtype=float)
    flat_a = [np.asarray(m, dtype=bool).ravel() for m in masks_a]
    flat_b = [np.asarray(m, dtype=bool).ravel() for m in masks_b]
    out = np.zeros((len(flat_a), len(flat_b)), dtype=float)
    for i, a in enumerate(flat_a):
        for j, b in enumerate(flat_b):
            inter = int(np.count_nonzero(a & b))
            union = int(np.count_nonzero(a | b))
            out[i, j] = inter / union if union else 0.0
    return out


def match_predictions(
    scores: np.ndarray, iou_matrix: np.ndarray, iou_threshold: float
) -> np.ndarray:
    """Skora göre sıralı greedy eşleştirme; dönen bool dizisi orijinal sıradadır."""
    sc = np.asarray(scores, dtype=float)
    iou = np.asarray(iou_matrix, dtype=float).reshape(len(sc), -1)
    tp = np.zeros(len(sc), dtype=bool)
    if len(sc) == 0 or iou.shape[1] == 0:
        return tp
    matched_gt: set[int] = set()
    for idx in np.argsort(-sc, kind="stable"):
        best_gt = -1
        best_iou = iou_threshold
        for gt_idx in range(iou.shape[1]):
            if gt_idx in matched_gt:
                continue
            value = float(iou[idx, gt_idx])
            if value >= best_iou and (best_gt == -1 or value > best_iou):
                best_gt = gt_idx
                best_iou = value
        if best_gt >= 0:
            matched_gt.add(best_gt)
            tp[idx] = True
    return tp


def compute_ap(tp_flags: np.ndarray, scores: np.ndarray, num_gt: int) -> float:
    """101-nokta interpolasyonlu Average Precision."""
    tp = np.asarray(tp_flags, dtype=bool)
    sc = np.asarray(scores, dtype=float)
    if num_gt <= 0 or tp.size == 0:
        return 0.0
    order = np.argsort(-sc, kind="stable")
    tp = tp[order]
    cum_tp = np.cumsum(tp).astype(float)
    cum_fp = np.cumsum(~tp).astype(float)
    recall = cum_tp / float(num_gt)
    precision = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)
    mrec = np.concatenate(([0.0], recall))
    mpre = np.concatenate(([1.0], precision))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    x = np.linspace(0.0, 1.0, 101)
    return float(np.trapezoid(np.interp(x, mrec, mpre), x))


def curve_metrics(
    scores: np.ndarray,
    tp_flags: np.ndarray,
    num_gt: int,
    thresholds: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sc = np.asarray(scores, dtype=float)
    tp = np.asarray(tp_flags, dtype=bool)
    th = np.asarray(thresholds, dtype=float)
    p = np.zeros(len(th), dtype=float)
    r = np.zeros(len(th), dtype=float)
    f1 = np.zeros(len(th), dtype=float)
    for i, t in enumerate(th):
        mask = sc >= t
        tpc = int(np.count_nonzero(tp & mask))
        fpc = int(np.count_nonzero((~tp) & mask))
        rec = tpc / float(num_gt) if num_gt > 0 else 0.0
        prec = tpc / float(tpc + fpc) if (tpc + fpc) > 0 else 0.0
        p[i] = prec
        r[i] = rec
        f1[i] = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return p, r, f1
