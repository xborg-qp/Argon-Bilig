"""
Yaprak bazlı kırpım, overlay ve izolasyon görünümleri.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from core.cv_engine import draw_diagnosis_overlay, fill_mask_holes, isolate_background


def crop_leaf(
    image_bgr: np.ndarray, bbox: tuple[int, int, int, int], pad: int = 8
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Yaprak bbox'ını pad ekleyerek kırpar; koordinatları görsel sınırlarına clamp eder."""
    h, w = image_bgr.shape[:2]
    x, y, bw, bh = [int(v) for v in bbox]
    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(w, x + bw + pad)
    y2 = min(h, y + bh + pad)
    if x2 <= x1 or y2 <= y1:
        return image_bgr[:0, :0].copy(), (0, 0, 0, 0)
    return image_bgr[y1:y2, x1:x2].copy(), (x1, y1, x2, y2)


def render_leaf_views(
    image_bgr: np.ndarray,
    leaf: dict[str, Any],
    lesion_visual_mask: np.ndarray | None,
    lesion_mask: np.ndarray | None = None,
    pad: int = 8,
) -> dict[str, np.ndarray]:
    """Seçili yaprak için kırpım, overlay ve siyah zemin izolasyon görünümlerini üretir."""
    crop, (x1, y1, x2, y2) = crop_leaf(image_bgr, leaf["bbox"], pad=pad)
    if crop.size == 0:
        empty = np.zeros((0, 0, 3), dtype=np.uint8)
        return {"crop": empty, "overlay": empty, "isolated": empty}

    mask = leaf.get("mask")
    if mask is None:
        mask = np.zeros(image_bgr.shape[:2], dtype=np.uint8)
    local_mask = mask[y1:y2, x1:x2]
    filled = fill_mask_holes(local_mask)
    isolated = isolate_background(crop, filled, bg_color=(0, 0, 0))

    visual = lesion_visual_mask
    if visual is None or not np.any(visual):
        visual = lesion_mask
    if visual is None:
        local_lesion = np.zeros(filled.shape, dtype=np.uint8)
    else:
        local_lesion = cv2.bitwise_and(visual[y1:y2, x1:x2], filled)

    overlay = draw_diagnosis_overlay(
        crop,
        [
            {
                "index": int(leaf.get("index", 0)),
                "mask": filled,
                "bbox": (0, 0, crop.shape[1], crop.shape[0]),
            }
        ],
        local_lesion,
        primary_index=int(leaf.get("index", 0)),
    )
    return {"crop": crop, "overlay": overlay, "isolated": isolated}
