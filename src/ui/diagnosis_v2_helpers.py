"""v2 teşhis ekranının saf yardımcıları (HTML özelliklerinin Streamlit karşılığı)."""

from __future__ import annotations

from typing import Any

import numpy as np

from core.cv_engine import draw_diagnosis_overlay, isolate_background
from ui.styles import safe_text

MAX_PHOTOS = 5
MAX_PHOTOS_WARNING = "En fazla 5 fotoğraf analiz edilebilir. Lütfen fazla fotoğrafları kaldırın."
_LABELS = {"healthy": "Sağlıklı", "mite": "Pas Akarı", "peacock": "Halkalı Leke"}
_COLORS = {"healthy": "#22c55e", "mite": "#f59e0b", "peacock": "#ef4444"}


def default_visual_mode(cfg) -> str:
    mode = (cfg.config.get("ui", {}) or {}).get("lesion_visual_mode", "balanced")
    return "sensitive" if mode == "sensitive" else "balanced"


def model_status_label(cfg, pipeline) -> str:
    if (
        pipeline is not None
        and getattr(pipeline, "yolo_session", None) is not None
        and getattr(pipeline, "classifier_session", None) is not None
    ):
        return "Modeller hazır"
    hf = cfg.huggingface_config
    models_dir = cfg.models_dir()
    yolo = models_dir / hf.get("yolo_filename", "yolov8_zeytin_seg.onnx")
    clf = models_dir / hf.get("classifier_filename", "efficientnet_classifier.onnx")
    if not (yolo.exists() and clf.exists()):
        return "Model dosyaları eksik"
    return "Modeller ilk analizde yüklenecek"


def render_probability_bars(probabilities: dict[str, float]) -> str:
    rows = []
    for key in ("healthy", "mite", "peacock"):
        try:
            value = max(0.0, min(100.0, float(probabilities.get(key, 0.0))))
        except (TypeError, ValueError):
            value = 0.0
        rows.append(
            f'<div style="display:flex;align-items:center;gap:8px;margin-bottom:4px;">'
            f'<span class="muted" style="width:90px;">{safe_text(_LABELS[key])}</span>'
            f'<div style="flex:1;background:#1e293b;border-radius:4px;height:10px;overflow:hidden;">'
            f'<div style="width:{value:.1f}%;background:{_COLORS[key]};height:100%;"></div></div>'
            f'<span class="muted" style="width:52px;text-align:right;">%{value:.1f}</span></div>'
        )
    return "".join(rows)


def render_meta_line(result: dict) -> str:
    severity = float(result.get("severity", 0.0))
    leaf_conf = float(result.get("leaf_confidence", 0.0))
    count = int(result.get("detected_leaf_count", len(result.get("leaves", []) or [])))
    return (
        f"Lezyon oranı: %{severity:.1f} · Yaprak güveni: %{leaf_conf:.1f} · "
        f"Tespit edilen yaprak: {count}"
    )


def render_isolated_view(image_bgr: np.ndarray, leaves: list[dict[str, Any]]) -> np.ndarray:
    black = np.zeros_like(image_bgr)
    if not leaves:
        return black
    mask = leaves[0].get("mask")
    if mask is None:
        return black
    return isolate_background(image_bgr, mask, bg_color=(0, 0, 0))


def render_overlay_view(image_bgr: np.ndarray, result: dict[str, Any]) -> np.ndarray:
    lesion = result.get("lesion_visual_mask")
    if lesion is None:
        lesion = result.get("lesion_mask")
    return draw_diagnosis_overlay(
        image_bgr,
        result.get("leaves", []) or [],
        lesion,
        primary_index=int(result.get("primary_index", 0)),
    )
