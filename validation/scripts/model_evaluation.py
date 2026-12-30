"""Yeni ONNX modelleri test setleri uzerinde degerlendirir; gorsel + Markdown rapor uretir.

Kullanim:
    PYTHONPATH=src .venv/bin/python validation/scripts/model_evaluation.py

Cikti: validation/results/model_evaluation/{README.md,classifier/,segmentation/}
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from core.cv_engine import letterbox_image, preprocess_for_classifier  # noqa: E402
from core.model_eval import (  # noqa: E402
    box_iou_matrix,
    classification_metrics,
    compute_ap,
    curve_metrics,
    mask_iou_matrix,
    match_predictions,
)

CLASS_NAMES = ("healthy", "mite", "peacock")
CLASS_LABELS = {"healthy": "Sağlıklı", "mite": "Pas Akarı", "peacock": "Halkalı Leke"}
CLASS_COLORS = {"healthy": "#22c55e", "mite": "#f59e0b", "peacock": "#ef4444"}
SEG_NAMES = ("leaf", "lesion")
SEG_LABELS = {"leaf": "Yaprak", "lesion": "Lezyon"}
SEG_COLORS = {"leaf": "#22c55e", "lesion": "#ef4444"}
IOU_THRESHOLDS = np.round(np.arange(0.5, 1.0, 0.05), 2)
CONF_THR = 0.25
NMS_IOU = 0.70
MAP_CONF = 0.001

FONT_PATHS = {
    False: ("/usr/share/fonts/TTF/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    True: ("/usr/share/fonts/TTF/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
}


def _font(size: int, bold: bool = False):
    for path in FONT_PATHS[bold]:
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def _jsonable(value):
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, float)):
        return round(float(value), 6)
    if isinstance(value, (np.integer,)):
        return int(value)
    return value


def _rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def plot_curves(series, xlabel: str, ylabel: str, title: str, path: Path) -> None:
    """series: [(label, xs, ys, color_hex, width), ...]"""
    w, h = 1200, 720
    img = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(img)
    x0, y0, x1, y1 = 90, 85, w - 40, h - 90
    for k in range(11):
        gx = x0 + (x1 - x0) * k / 10
        gy = y1 - (y1 - y0) * k / 10
        draw.line([(gx, y0), (gx, y1)], fill=(232, 232, 232))
        draw.line([(x0, gy), (x1, gy)], fill=(232, 232, 232))
        draw.text((gx - 14, y1 + 8), f"{k / 10:.1f}", fill=(70, 70, 70), font=_font(16))
        draw.text((x0 - 46, gy - 10), f"{k / 10:.1f}", fill=(70, 70, 70), font=_font(16))
    draw.rectangle([x0, y0, x1, y1], outline=(40, 40, 40), width=2)
    draw.text((20, 22), title, fill=(20, 20, 20), font=_font(24, True))
    draw.text((x0, y0 - 30), ylabel, fill=(20, 20, 20), font=_font(17))
    draw.text(((x0 + x1) // 2 - 60, y1 + 48), xlabel, fill=(20, 20, 20), font=_font(18))
    legend_y = y0 + 12
    for label, xs, ys, color, width in series:
        rgb = _rgb(color)
        pts = []
        for x, y in zip(xs, ys):
            px = x0 + (x1 - x0) * float(np.clip(x, 0.0, 1.0))
            py = y1 - (y1 - y0) * float(np.clip(y, 0.0, 1.0))
            pts.append((px, py))
        if len(pts) >= 2:
            draw.line(pts, fill=rgb, width=int(width), joint="curve")
        elif len(pts) == 1:
            draw.ellipse([pts[0][0] - 3, pts[0][1] - 3, pts[0][0] + 3, pts[0][1] + 3], fill=rgb)
        legend_x = x1 - 250
        draw.line([(legend_x, legend_y + 10), (legend_x + 32, legend_y + 10)], fill=rgb, width=int(width))
        draw.text((legend_x + 42, legend_y), label, fill=(20, 20, 20), font=_font(16))
        legend_y += 27
    img.save(path)


def plot_confusion_matrix(cm, labels, title: str, path: Path, normalize: bool = False) -> None:
    arr = np.asarray(cm, dtype=float)
    if normalize:
        totals = arr.sum(axis=1, keepdims=True)
        arr = np.divide(arr, totals, out=np.zeros_like(arr), where=totals > 0)
    n = arr.shape[0]
    cell = 120
    left, top = 190, 100
    width = n * cell
    img = Image.new("RGB", (left + width + 50, top + width + 90), "white")
    draw = ImageDraw.Draw(img)
    draw.text((20, 20), title, fill=(20, 20, 20), font=_font(22, True))
    scale = max(float(arr.max()), 1.0) if not normalize else 1.0
    for i in range(n):
        draw.text((15, top + i * cell + cell // 2 - 12), str(labels[i]), fill=(20, 20, 20), font=_font(16))
        draw.text((left + i * cell + 8, top - 34), str(labels[i]), fill=(20, 20, 20), font=_font(16))
        for j in range(n):
            v = float(arr[i, j])
            intensity = min(1.0, max(0.0, v / scale if scale else 0.0))
            bg = (int(255 - 180 * intensity), int(255 - 120 * intensity), int(255 - 40 * intensity))
            x_a, y_a = left + j * cell, top + i * cell
            draw.rectangle([x_a, y_a, x_a + cell, y_a + cell], fill=bg, outline=(80, 80, 80), width=1)
            text = f"{v:.2f}" if normalize else f"{int(round(v))}"
            draw.text((x_a + 12, y_a + cell // 2 - 12), text, fill=(10, 10, 10), font=_font(18, True))
    draw.text((left + width // 2 - 40, top + width + 25), "Tahmin", fill=(40, 40, 40), font=_font(18, True))
    draw.text((20, top + width + 25), "Gerçek ↓ / Tahmin →", fill=(40, 40, 40), font=_font(14))
    img.save(path)




def save_tile_grid(tiles, title: str, path: Path, cols: int = 4, tile_w: int = 400, tile_h: int = 300) -> None:
    """tiles: [(PIL.Image, caption, color_or_None), ...] -> tek JPEG ızgara."""
    import math
    pad, header, title_h = 8, 26, 44
    rows = max(1, math.ceil(len(tiles) / cols))
    width = cols * tile_w + (cols + 1) * pad
    height = title_h + rows * (tile_h + header) + (rows + 1) * pad
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 8), title, fill=(20, 20, 20), font=_font(22, True))
    for idx, (tile, caption, color) in enumerate(tiles):
        r, c = divmod(idx, cols)
        x = pad + c * (tile_w + pad)
        y = title_h + pad + r * (tile_h + header + pad)
        canvas.paste(tile.resize((tile_w, tile_h)), (x, y))
        draw.rectangle([x, y + tile_h, x + tile_w, y + tile_h + header], fill=(245, 245, 245), outline=(205, 205, 205))
        draw.text((x + 6, y + tile_h + 4), caption, fill=color or (25, 25, 25), font=_font(14, True))
    canvas.save(path, quality=92)


def _sample_rows(rows: list[dict], count: int, seed: int) -> list[dict]:
    if not rows:
        return []
    rng = np.random.default_rng(seed)
    indices = sorted(rng.choice(len(rows), size=min(count, len(rows)), replace=False).tolist())
    return [rows[i] for i in indices]


def _classifier_batch_tiles(rows, data_dir, probs=None, y_pred=None):
    tiles = []
    for i, row in enumerate(rows):
        filename = row.get("isolated_filename") or row["new_filename"]
        path = data_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"Sınıflandırma görseli yok: {path}")
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Görsel okunamadı: {path}")
        tile = Image.fromarray(cv2.cvtColor(cv2.resize(img, (224, 224)), cv2.COLOR_BGR2RGB))
        true_cls = row["class"]
        caption = f"gerçek: {CLASS_LABELS[true_cls]}"
        color = None
        if probs is not None and y_pred is not None:
            pred_idx = int(y_pred[i])
            ok = CLASS_NAMES[pred_idx] == true_cls
            caption += f" | tahmin: {CLASS_LABELS[CLASS_NAMES[pred_idx]]} %{float(probs[i][pred_idx]) * 100:.0f}"
            color = (16, 140, 70) if ok else (200, 40, 40)
        tiles.append((tile, caption, color))
    return tiles


def _predict_classifier_rows(session, input_name: str, rows, data_dir: Path):
    y_true, y_pred, probs_parts = [], [], []
    for start in range(0, len(rows), 16):
        batch = rows[start:start + 16]
        tensors = []
        for row in batch:
            filename = row.get("isolated_filename") or row["new_filename"]
            path = data_dir / filename
            if not path.is_file():
                raise FileNotFoundError(f"Sınıflandırma görseli yok: {path}")
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Görsel okunamadı: {path}")
            cls = row.get("class", "")
            if cls not in CLASS_NAMES:
                raise ValueError(f"Bilinmeyen sınıf {cls!r}: {path}")
            y_true.append(CLASS_NAMES.index(cls))
            tensors.append(preprocess_for_classifier(image, 224)[0])
        logits = session.run(None, {input_name: np.stack(tensors).astype(np.float32)})[0]
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs_parts.append(probs)
        y_pred.extend(np.argmax(probs, axis=1).tolist())
    probs_arr = np.concatenate(probs_parts, axis=0) if probs_parts else np.zeros((0, len(CLASS_NAMES)))
    return np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int), probs_arr


# ------------------------------ Sınıflandırıcı ------------------------------


def _report_rows_from_metrics(metrics: dict, names: tuple[str, ...]) -> list[list]:
    rows = []
    for i, name in enumerate(names):
        c = metrics["per_class"][i]
        rows.append([name, c["precision"], c["recall"], c["f1"], c["support"]])
    return rows


def evaluate_classifier(models_dir: Path, data_dir: Path, out_dir: Path) -> dict:
    manifest = data_dir / "classification_manifest.csv"
    model_path = models_dir / "efficientnet_classifier.onnx"
    if not manifest.is_file():
        raise FileNotFoundError(f"Sınıflandırma manifesti yok: {manifest}")
    if not model_path.is_file():
        raise FileNotFoundError(f"Model yok: {model_path}")
    with manifest.open(newline="", encoding="utf-8") as handle:
        all_rows = list(csv.DictReader(handle))
    rows = [r for r in all_rows if r.get("split") == "test"]
    if not rows:
        raise ValueError("classification_manifest.csv içinde test split'i boş.")

    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    yt, yp, probs_arr = _predict_classifier_rows(session, input_name, rows, data_dir)
    metrics = classification_metrics(yt, yp, len(CLASS_NAMES))

    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "classification_report.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["", "precision", "recall", "f1-score", "support"])
        for name, c in zip(CLASS_NAMES, metrics["per_class"]):
            writer.writerow([name, f"{c['precision']:.4f}", f"{c['recall']:.4f}", f"{c['f1']:.4f}", f"{float(c['support']):.1f}"])
        writer.writerow(["accuracy", f"{metrics['accuracy']:.4f}", f"{metrics['accuracy']:.4f}", f"{metrics['accuracy']:.4f}", f"{float(len(yt)):.1f}"])
        writer.writerow(["macro avg", f"{metrics['macro_precision']:.4f}", f"{metrics['macro_recall']:.4f}", f"{metrics['macro_f1']:.4f}", f"{float(len(yt)):.1f}"])
        writer.writerow(["weighted avg", f"{metrics['weighted_precision']:.4f}", f"{metrics['weighted_recall']:.4f}", f"{metrics['weighted_f1']:.4f}", f"{float(len(yt)):.1f}"])

    cm = metrics["confusion_matrix"]
    plot_confusion_matrix(cm, [CLASS_LABELS[n] for n in CLASS_NAMES], "Sınıflandırıcı — Karışıklık Matrisi", out_dir / "confusion_matrix.png", normalize=False)
    plot_confusion_matrix(cm, [CLASS_LABELS[n] for n in CLASS_NAMES], "Sınıflandırıcı — Normalleştirilmiş Karışıklık Matrisi", out_dir / "confusion_matrix_normalized.png", normalize=True)

    thresholds_asc = np.linspace(0.0, 1.0, 101)
    thresholds_desc = np.linspace(1.0, 0.0, 201)
    pr_series, f1_series = [], []
    mean_r, mean_p, mean_f1 = [], [], []
    for name in CLASS_NAMES:
        idx = CLASS_NAMES.index(name)
        positive = yt == idx
        num_pos = int(positive.sum())
        p_desc, r_desc, _ = curve_metrics(probs_arr[:, idx], positive, num_pos, thresholds_desc)
        p_asc, r_asc, f1_asc = curve_metrics(probs_arr[:, idx], positive, num_pos, thresholds_asc)
        color = CLASS_COLORS[name]
        pr_series.append((CLASS_LABELS[name], r_desc, p_desc, color, 3))
        f1_series.append((CLASS_LABELS[name], thresholds_asc, f1_asc, color, 3))
        mean_r.append(r_desc)
        mean_p.append(p_desc)
        mean_f1.append(f1_asc)
    pr_series.append(("Ortalama", np.mean(mean_r, axis=0), np.mean(mean_p, axis=0), "#111111", 4))
    f1_series.append(("Ortalama", thresholds_asc, np.mean(mean_f1, axis=0), "#111111", 4))
    plot_curves(pr_series, "Recall", "Precision", "Sınıflandırıcı — Precision-Recall", out_dir / "pr_curve.png")
    plot_curves(f1_series, "Güven eşiği", "F1", "Sınıflandırıcı — F1-Güven", out_dir / "f1_curve.png")

    train_rows = _sample_rows([r for r in all_rows if r.get("split") == "train"], 16, 42)
    val_rows = _sample_rows([r for r in all_rows if r.get("split") == "val"], 16, 43)
    # test probs/yp aligned with `rows`; sample indices relative to rows
    rng = np.random.default_rng(44)
    test_idx = sorted(rng.choice(len(rows), size=min(16, len(rows)), replace=False).tolist())
    test_probs_s = probs_arr[test_idx]
    test_pred_s = yp[test_idx]
    val_true, val_pred, val_probs = _predict_classifier_rows(session, input_name, val_rows, data_dir)
    save_tile_grid(
        _classifier_batch_tiles(train_rows, data_dir), "Sınıflandırıcı — Eğitim örnekleri (train_batch0)",
        out_dir / "train_batch0.jpg", cols=4, tile_w=224, tile_h=224,
    )
    save_tile_grid(
        _classifier_batch_tiles(val_rows, data_dir, val_probs, val_pred), "Sınıflandırıcı — Doğrulama tahminleri (val_batch0_pred)",
        out_dir / "val_batch0_pred.jpg", cols=4, tile_w=224, tile_h=224,
    )
    save_tile_grid(
        _classifier_batch_tiles([rows[i] for i in test_idx], data_dir, test_probs_s, test_pred_s),
        "Sınıflandırıcı — Test tahminleri (test_batch0_pred)",
        out_dir / "test_batch0_pred.jpg", cols=4, tile_w=224, tile_h=224,
    )

    payload = _jsonable({
        "model": model_path.name,
        "test_count": int(len(yt)),
        "class_order": list(CLASS_NAMES),
        "accuracy": metrics["accuracy"],
        "macro_precision": metrics["macro_precision"],
        "macro_recall": metrics["macro_recall"],
        "macro_f1": metrics["macro_f1"],
        "weighted_precision": metrics["weighted_precision"],
        "weighted_recall": metrics["weighted_recall"],
        "weighted_f1": metrics["weighted_f1"],
        "per_class": {
            name: {
                "precision": metrics["per_class"][i]["precision"],
                "recall": metrics["per_class"][i]["recall"],
                "f1": metrics["per_class"][i]["f1"],
                "support": metrics["per_class"][i]["support"],
            }
            for i, name in enumerate(CLASS_NAMES)
        },
        "confusion_matrix": cm,
    })
    (out_dir / "metrics.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


# ------------------------------- Segmentasyon -------------------------------


def _nms_indices(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> list[int]:
    if len(scores) == 0:
        return []
    order = list(np.argsort(-scores, kind="stable"))
    keep: list[int] = []
    while order:
        i = order.pop(0)
        keep.append(int(i))
        if not order:
            break
        ious = box_iou_matrix(boxes[i:i + 1], boxes[order])[0]
        order = [j for j, v in zip(order, ious) if v <= iou_thr]
    return keep


def _proto_mask_to_original(proto: np.ndarray, coeffs: np.ndarray, cx: float, cy: float, w: float, h: float, meta: dict) -> np.ndarray:
    logits = np.tensordot(coeffs, proto, axes=(0, 0))
    binary = (1.0 / (1.0 + np.exp(-logits)) > 0.5).astype(np.uint8) * 255
    size = proto.shape[1]
    x0, y0 = max(0, int(cx - w / 2)), max(0, int(cy - h / 2))
    x1, y1 = min(size, int(cx + w / 2)), min(size, int(cy + h / 2))
    mask160 = np.zeros((size, size), dtype=np.uint8)
    mask160[y0:y1, x0:x1] = binary[y0:y1, x0:x1]
    up = cv2.resize(mask160, (meta["target_size"], meta["target_size"]), interpolation=cv2.INTER_NEAREST)
    crop = up[meta["pad_y"]:meta["pad_y"] + meta["scaled_h"], meta["pad_x"]:meta["pad_x"] + meta["scaled_w"]]
    orig = cv2.resize(crop, (meta["orig_w"], meta["orig_h"]), interpolation=cv2.INTER_NEAREST)
    return (orig > 0)


def _load_gt_labels(label_path: Path, width: int, height: int) -> list[dict]:
    if not label_path.is_file():
        raise FileNotFoundError(f"Etiket yok: {label_path}")
    items = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 7:
            continue
        cls = int(parts[0])
        coords = np.asarray([float(v) for v in parts[1:]], dtype=np.float32).reshape(-1, 2)
        pts = np.column_stack([coords[:, 0] * width, coords[:, 1] * height]).round().astype(np.int32)
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.fillPoly(mask, [pts], 1)
        ys, xs = np.where(mask > 0)
        if len(xs) == 0:
            continue
        items.append({
            "class": cls,
            "bbox": np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], dtype=float),
            "mask": mask.astype(bool),
        })
    return items


def _seg_overlay_tile(image: np.ndarray, gt_items=None, preds=None, tile_w: int = 400, tile_h: int = 300) -> Image.Image:
    base = cv2.resize(image, (tile_w, tile_h))
    layer = base.astype(np.float32)
    contours = []
    for cls_idx, color in ((0, (94, 197, 34)), (1, (40, 40, 230))):
        if preds is None:
            masks = [g["mask"] for g in (gt_items or []) if g["class"] == cls_idx]
        else:
            masks = [p["mask"] for p in preds.get(cls_idx, []) if p["score"] >= CONF_THR]
        for mask in masks:
            m = cv2.resize(mask.astype(np.uint8), (tile_w, tile_h), interpolation=cv2.INTER_NEAREST) > 0
            layer[m] = layer[m] * 0.65 + np.asarray(color, dtype=np.float32) * 0.35
            contours.append((m.astype(np.uint8) * 255, color))
    out = np.clip(layer, 0, 255).astype(np.uint8)
    for cmask, color in contours:
        cnts, _ = cv2.findContours(cmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, color, 2)
    return Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))


def _seg_caption(gt_items=None, preds=None) -> str:
    if preds is None:
        n0 = sum(1 for g in (gt_items or []) if g["class"] == 0)
        n1 = sum(1 for g in (gt_items or []) if g["class"] == 1)
        return f"GT: Yaprak {n0}, Lezyon {n1}"
    n0 = sum(1 for p in preds.get(0, []) if p["score"] >= CONF_THR)
    n1 = sum(1 for p in preds.get(1, []) if p["score"] >= CONF_THR)
    return f"Tahmin: Yaprak {n0}, Lezyon {n1}"


def _decode_seg_image(session, input_name: str, image: np.ndarray) -> tuple[dict, dict]:
    lb, meta = letterbox_image(image, target_size=640)
    rgb = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    tensor = np.transpose(rgb, (2, 0, 1))[None].astype(np.float32)
    outputs = session.run(None, {input_name: tensor})
    box = next((o[0] for o in outputs if o.ndim == 3), None)
    proto = next((o[0] for o in outputs if o.ndim == 4), None)
    if box is None or proto is None:
        raise ValueError("Beklenmeyen segmentasyon çıktısı.")
    num_pred = box.shape[1]
    cls_scores = np.stack([box[4, :], box[5, :]], axis=0)  # (2, N)
    cls_idx = np.argmax(cls_scores, axis=0)
    scores = cls_scores[cls_idx, np.arange(num_pred)]
    keep_any = np.where(scores >= MAP_CONF)[0]

    predictions: dict[int, list[dict]] = {0: [], 1: []}
    scale = meta["scale"]
    for c in (0, 1):
        idxs = [int(i) for i in keep_any if int(cls_idx[i]) == c]
        if not idxs:
            continue
        idxs = sorted(idxs, key=lambda i: -float(scores[i]))
        cand = idxs
        boxes640 = []
        for i in cand[:1000]:
            cx, cy, w, h = [float(v) for v in box[0:4, i]]
            x1 = (cx - w / 2 - meta["pad_x"]) / scale
            y1 = (cy - h / 2 - meta["pad_y"]) / scale
            x2 = (cx + w / 2 - meta["pad_x"]) / scale
            y2 = (cy + h / 2 - meta["pad_y"]) / scale
            boxes640.append([max(0.0, x1), max(0.0, y1), min(float(meta["orig_w"]), x2), min(float(meta["orig_h"]), y2)])
        boxes_arr = np.asarray(boxes640, dtype=float)
        cand_scores = np.asarray([float(scores[i]) for i in cand[:1000]], dtype=float)
        kept = _nms_indices(boxes_arr, cand_scores, NMS_IOU)[:300]
        for k in kept:
            i = cand[k]
            cx, cy, w, h = [float(v) / 4.0 for v in box[0:4, i]]
            mask = _proto_mask_to_original(proto, box[6:38, i], cx, cy, w, h, meta)
            predictions[c].append({
                "score": float(scores[i]),
                "bbox": boxes_arr[k],
                "mask": mask,
            })
    return predictions, {"meta": meta, "num_gt": None}


def evaluate_segmentation(models_dir: Path, data_dir: Path, out_dir: Path) -> dict:
    model_path = models_dir / "yolov8_zeytin_seg.onnx"
    if not model_path.is_file():
        raise FileNotFoundError(f"Model yok: {model_path}")
    test_root = data_dir / "test"
    image_paths = sorted((test_root / "images").glob("*"))
    image_paths = [p for p in image_paths if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
    if not image_paths:
        raise ValueError(f"Segmentasyon test görselleri bulunamadı: {test_root / 'images'}")
    labels_dir = test_root / "labels"

    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    gt_counts = {0: 0, 1: 0}
    scores_all = {c: [] for c in (0, 1)}
    tp_box = {int(t * 100): {c: [] for c in (0, 1)} for t in IOU_THRESHOLDS}
    tp_mask = {int(t * 100): {c: [] for c in (0, 1)} for t in IOU_THRESHOLDS}
    cm = np.zeros((3, 3), dtype=np.int64)

    for image_number, image_path in enumerate(image_paths, start=1):
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Görsel okunamadı: {image_path}")
        h, w = image.shape[:2]
        gt_items = _load_gt_labels(labels_dir / f"{image_path.stem}.txt", w, h)
        gt_by_class = {0: [], 1: []}
        gt_semantic = np.zeros((h, w), dtype=np.uint8)
        for item in gt_items:
            if item["class"] in gt_by_class:
                gt_by_class[item["class"]].append(item)
                gt_counts[item["class"]] += 1
                # leaf=1, lesion=2; lezyon sonra boyanir
                gt_semantic[item["mask"]] = item["class"] + 1

        preds, _ = _decode_seg_image(session, input_name, image)
        pred_semantic = np.zeros((h, w), dtype=np.uint8)
        for c in (0, 1):
            preds_c = preds[c]
            if preds_c:
                scores_c = np.asarray([p["score"] for p in preds_c], dtype=float)
                scores_all[c].extend(scores_c.tolist())
                gt_boxes = [g["bbox"] for g in gt_by_class[c]]
                gt_masks = [g["mask"] for g in gt_by_class[c]]
                boxes_p = np.asarray([p["bbox"] for p in preds_c], dtype=float)
                boxes_g = np.asarray(gt_boxes, dtype=float) if gt_boxes else np.zeros((0, 4))
                iou_b = box_iou_matrix(boxes_p, boxes_g)
                iou_m = mask_iou_matrix([p["mask"] for p in preds_c], gt_masks)
                for t in IOU_THRESHOLDS:
                    key = int(t * 100)
                    tp_box[key][c].extend(match_predictions(scores_c, iou_b, float(t)).tolist())
                    tp_mask[key][c].extend(match_predictions(scores_c, iou_m, float(t)).tolist())
                for p in preds_c:
                    if p["score"] >= CONF_THR:
                        pred_semantic[p["mask"]] = c + 1
        flat = gt_semantic.ravel().astype(np.int64) * 3 + pred_semantic.ravel().astype(np.int64)
        cm += np.bincount(flat, minlength=9).reshape(3, 3)
        if image_number % 25 == 0 or image_number == len(image_paths):
            print(f"[segmentasyon] {image_number}/{len(image_paths)}", flush=True)

    def modality_metrics(tp_dict: dict, scores_dict: dict) -> dict:
        ap = {}
        for t in IOU_THRESHOLDS:
            ap[float(t)] = []
            for c in (0, 1):
                tp_arr = np.asarray(tp_dict[int(t * 100)][c], dtype=bool)
                sc_arr = np.asarray(scores_dict[c], dtype=float)
                ap[float(t)].append(compute_ap(tp_arr, sc_arr, gt_counts[c]))
        per_class = {}
        for c in (0, 1):
            tp_arr = np.asarray(tp_dict[50][c], dtype=bool)
            sc_arr = np.asarray(scores_dict[c], dtype=float)
            mask = sc_arr >= CONF_THR
            tp_n = int(np.count_nonzero(tp_arr & mask))
            fp_n = int(np.count_nonzero((~tp_arr) & mask))
            fn_n = gt_counts[c] - tp_n
            precision = tp_n / (tp_n + fp_n) if (tp_n + fp_n) else 0.0
            recall = tp_n / gt_counts[c] if gt_counts[c] else 0.0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
            per_class[SEG_NAMES[c]] = {
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "ap50": ap[0.5][c],
                "ap50_95": float(np.mean([ap[float(t)][c] for t in IOU_THRESHOLDS])),
                "support": gt_counts[c],
            }
        return {
            "map50": float(np.mean(ap[0.5])),
            "map50_95": float(np.mean([np.mean(ap[float(t)]) for t in IOU_THRESHOLDS])),
            "per_class": per_class,
            "tp50": tp_dict[50],
        }, ap

    box_metrics, _ = modality_metrics(tp_box, scores_all)
    mask_metrics, _ = modality_metrics(tp_mask, scores_all)

    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "segmentation_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["modality", "class", "precision", "recall", "f1", "ap50", "ap50_95", "support"])
        for modality_name, data in (("box", box_metrics), ("mask", mask_metrics)):
            for c in SEG_NAMES:
                row = data["per_class"][c]
                writer.writerow([
                    modality_name, c, f"{row['precision']:.4f}", f"{row['recall']:.4f}",
                    f"{row['f1']:.4f}", f"{row['ap50']:.4f}", f"{row['ap50_95']:.4f}", row["support"],
                ])
            macro_p = float(np.mean([data["per_class"][c]["precision"] for c in SEG_NAMES]))
            macro_r = float(np.mean([data["per_class"][c]["recall"] for c in SEG_NAMES]))
            macro_f1 = float(np.mean([data["per_class"][c]["f1"] for c in SEG_NAMES]))
            writer.writerow([
                modality_name, "all", f"{macro_p:.4f}", f"{macro_r:.4f}", f"{macro_f1:.4f}",
                f"{data['map50']:.4f}", f"{data['map50_95']:.4f}", sum(gt_counts.values()),
            ])

    seg_labels = ["Arka plan", "Yaprak", "Lezyon"]
    plot_confusion_matrix(cm, seg_labels, "Segmentasyon — Piksel Karışıklık Matrisi", out_dir / "confusion_matrix.png", normalize=False)
    plot_confusion_matrix(cm, seg_labels, "Segmentasyon — Normalleştirilmiş Piksel Karışıklık Matrisi", out_dir / "confusion_matrix_normalized.png", normalize=True)

    thresholds_asc = np.linspace(0.0, 1.0, 101)
    thresholds_desc = np.linspace(1.0, 0.0, 201)
    for modality_name, tp_dict in (("box", tp_box), ("mask", tp_mask)):
        pr_series, f1_series, p_series, r_series = [], [], [], []
        mean_p_desc, mean_r_desc = [], []
        mean_p_asc, mean_r_asc, mean_f1_asc = [], [], []
        for c in (0, 1):
            tp_arr = np.asarray(tp_dict[50][c], dtype=bool)
            sc_arr = np.asarray(scores_all[c], dtype=float)
            p_desc, r_desc, _ = curve_metrics(sc_arr, tp_arr, gt_counts[c], thresholds_desc)
            p_asc, r_asc, f1_asc = curve_metrics(sc_arr, tp_arr, gt_counts[c], thresholds_asc)
            label = SEG_LABELS[SEG_NAMES[c]]
            color = SEG_COLORS[SEG_NAMES[c]]
            pr_series.append((label, r_desc, p_desc, color, 3))
            f1_series.append((label, thresholds_asc, f1_asc, color, 3))
            p_series.append((label, thresholds_asc, p_asc, color, 3))
            r_series.append((label, thresholds_asc, r_asc, color, 3))
            mean_p_desc.append(p_desc)
            mean_r_desc.append(r_desc)
            mean_p_asc.append(p_asc)
            mean_r_asc.append(r_asc)
            mean_f1_asc.append(f1_asc)
        pr_series.append(("Ortalama", np.mean(mean_r_desc, axis=0), np.mean(mean_p_desc, axis=0), "#111111", 4))
        f1_series.append(("Ortalama", thresholds_asc, np.mean(mean_f1_asc, axis=0), "#111111", 4))
        p_series.append(("Ortalama", thresholds_asc, np.mean(mean_p_asc, axis=0), "#111111", 4))
        r_series.append(("Ortalama", thresholds_asc, np.mean(mean_r_asc, axis=0), "#111111", 4))
        prefix = modality_name
        plot_curves(pr_series, "Recall", "Precision", f"Segmentasyon ({prefix}) — Precision-Recall", out_dir / f"{prefix}_pr_curve.png")
        plot_curves(f1_series, "Güven eşiği", "F1", f"Segmentasyon ({prefix}) — F1-Güven", out_dir / f"{prefix}_f1_curve.png")
        plot_curves(p_series, "Güven eşiği", "Precision", f"Segmentasyon ({prefix}) — Precision-Güven", out_dir / f"{prefix}_p_curve.png")
        plot_curves(r_series, "Güven eşiği", "Recall", f"Segmentasyon ({prefix}) — Recall-Güven", out_dir / f"{prefix}_r_curve.png")

    # Örnek yaprak ızgaraları (train_batch0 / test_batch0-1 etiket ve tahmin)
    rng = np.random.default_rng(45)
    test_sample = sorted(rng.choice(len(image_paths), size=min(32, len(image_paths)), replace=False).tolist())
    test_subsets = [test_sample[:16], test_sample[16:32]]
    for batch_idx, subset in enumerate(test_subsets):
        if not subset:
            continue
        label_tiles, pred_tiles = [], []
        for idx in subset:
            image_path = image_paths[idx]
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Görsel okunamadı: {image_path}")
            h, w = image.shape[:2]
            gt_items = _load_gt_labels(labels_dir / f"{image_path.stem}.txt", w, h)
            preds, _ = _decode_seg_image(session, input_name, image)
            label_tiles.append((_seg_overlay_tile(image, gt_items=gt_items), _seg_caption(gt_items=gt_items), None))
            pred_tiles.append((_seg_overlay_tile(image, preds=preds), _seg_caption(preds=preds), None))
        save_tile_grid(
            label_tiles, f"Segmentasyon — Test Batch {batch_idx} Etiketler (test_batch{batch_idx}_labels)",
            out_dir / f"test_batch{batch_idx}_labels.jpg",
        )
        save_tile_grid(
            pred_tiles, f"Segmentasyon — Test Batch {batch_idx} Tahminler (test_batch{batch_idx}_pred)",
            out_dir / f"test_batch{batch_idx}_pred.jpg",
        )

    train_root = data_dir / "train"
    train_image_paths = sorted(
        p for p in (train_root / "images").glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")
    )
    if train_image_paths:
        pick = sorted(rng.choice(len(train_image_paths), size=min(16, len(train_image_paths)), replace=False).tolist())
        tiles = []
        for idx in pick:
            image_path = train_image_paths[idx]
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Görsel okunamadı: {image_path}")
            h, w = image.shape[:2]
            gt_items = _load_gt_labels(train_root / "labels" / f"{image_path.stem}.txt", w, h)
            tiles.append((_seg_overlay_tile(image, gt_items=gt_items), _seg_caption(gt_items=gt_items), None))
        save_tile_grid(tiles, "Segmentasyon — Eğitim Örnekleri (train_batch0_labels)", out_dir / "train_batch0_labels.jpg")

    payload = _jsonable({
        "model": model_path.name,
        "test_images": len(image_paths),
        "classes": list(SEG_NAMES),
        "iou_thresholds": IOU_THRESHOLDS,
        "confidence_threshold": CONF_THR,
        "nms_iou": NMS_IOU,
        "box": {"map50": box_metrics["map50"], "map50_95": box_metrics["map50_95"], "per_class": box_metrics["per_class"]},
        "mask": {"map50": mask_metrics["map50"], "map50_95": mask_metrics["map50_95"], "per_class": mask_metrics["per_class"]},
        "confusion_matrix": cm,
    })
    (out_dir / "metrics.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


# ---------------------------------- Rapor ----------------------------------


def write_report(root_out: Path, clf: dict, seg: dict) -> None:
    clf_rows = "\n".join(
        f"| {CLASS_LABELS[name]} | {clf['per_class'][name]['precision']:.3f} | "
        f"{clf['per_class'][name]['recall']:.3f} | {clf['per_class'][name]['f1']:.3f} | "
        f"{clf['per_class'][name]['support']} |"
        for name in CLASS_NAMES
    )
    seg_rows = []
    for modality in ("box", "mask"):
        for c in SEG_NAMES:
            row = seg[f"{modality}"]["per_class"][c]
            seg_rows.append(
                f"| {modality} | {SEG_LABELS[c]} | {row['precision']:.3f} | {row['recall']:.3f} | "
                f"{row['f1']:.3f} | {row['ap50']:.3f} | {row['ap50_95']:.3f} | {row['support']} |"
            )
    seg_rows = "\n".join(seg_rows)
    text = f"""# Model Değerlendirme Raporu

**Tarih:** 2026-12-31  
**Değerlendirilen modeller:** `models/onnx/efficientnet_classifier.onnx` (EfficientNet-B0),
`models/onnx/yolov8_zeytin_seg.onnx` (YOLOv8s-seg)  
**Kapsam:** Yalnızca test kümeleri; eğitim eğrileri yoktur.

## Özet

| Model | Test kümesi | Ana sonuç |
|---|---|---|
| Sınıflandırıcı | {clf['test_count']} izole yaprak kırpımı | Accuracy {clf['accuracy']:.4f} · Macro F1 {clf['macro_f1']:.4f} |
| Segmentasyon (box) | {seg['test_images']} görsel | mAP50 {seg['box']['map50']:.4f} · mAP50-95 {seg['box']['map50_95']:.4f} |
| Segmentasyon (mask) | {seg['test_images']} görsel | mAP50 {seg['mask']['map50']:.4f} · mAP50-95 {seg['mask']['map50_95']:.4f} |

## Sınıflandırıcı — EfficientNet-B0

Test split: {clf['test_count']} görsel. Sınıf sırası: `healthy, mite, peacock`.
Weighted precision {clf['weighted_precision']:.4f} · weighted recall {clf['weighted_recall']:.4f} · weighted F1 {clf['weighted_f1']:.4f}.

| Sınıf | Precision | Recall | F1 | Support |
|---|---|---|---|---|
{clf_rows}

![Sınıflandırıcı karışıklık matrisi](classifier/confusion_matrix.png)
![Sınıflandırıcı normalize karışıklık matrisi](classifier/confusion_matrix_normalized.png)
![Sınıflandırıcı PR eğrisi](classifier/pr_curve.png)
![Sınıflandırıcı F1 eğrisi](classifier/f1_curve.png)

Örnek yaprak ızgaraları (`train_batch0.jpg`, `val_batch0_pred.jpg`, `test_batch0_pred.jpg`):

![Sınıflandırıcı eğitim örnekleri](classifier/train_batch0.jpg)
![Sınıflandırıcı doğrulama tahminleri](classifier/val_batch0_pred.jpg)
![Sınıflandırıcı test tahminleri](classifier/test_batch0_pred.jpg)

Ayrıntı: [`classifier/classification_report.csv`](classifier/classification_report.csv), [`classifier/metrics.json`](classifier/metrics.json)

## Segmentasyon — YOLOv8s-seg

Test split: {seg['test_images']} görsel. Sınıflar: `0=leaf`, `1=lesion`.
Güven eşiği: {seg['confidence_threshold']} (P/R/F1), NMS IoU: {seg['nms_iou']}; AP için güven alt sınırı {MAP_CONF}, IoU eşikleri 0.50:0.05:0.95.

| Modalite | Sınıf | Precision | Recall | F1 | AP50 | AP50-95 | Support |
|---|---|---|---|---|---|---|---|
{seg_rows}

![Segmentasyon box PR](segmentation/box_pr_curve.png)
![Segmentasyon mask PR](segmentation/mask_pr_curve.png)
![Segmentasyon box F1](segmentation/box_f1_curve.png)
![Segmentasyon mask F1](segmentation/mask_f1_curve.png)
![Segmentasyon box P](segmentation/box_p_curve.png)
![Segmentasyon box R](segmentation/box_r_curve.png)
![Segmentasyon mask P](segmentation/mask_p_curve.png)
![Segmentasyon mask R](segmentation/mask_r_curve.png)
![Segmentasyon karışıklık matrisi](segmentation/confusion_matrix.png)
![Segmentasyon normalize karışıklık matrisi](segmentation/confusion_matrix_normalized.png)

Örnek yaprak ızgaraları (`train_batch0_labels.jpg`, `test_batch0-1_labels/pred.jpg`):

![Segmentasyon eğitim etiketleri](segmentation/train_batch0_labels.jpg)
![Segmentasyon test batch 0 etiketler](segmentation/test_batch0_labels.jpg)
![Segmentasyon test batch 0 tahminler](segmentation/test_batch0_pred.jpg)
![Segmentasyon test batch 1 etiketler](segmentation/test_batch1_labels.jpg)
![Segmentasyon test batch 1 tahminler](segmentation/test_batch1_pred.jpg)

Ayrıntı: [`segmentation/segmentation_metrics.csv`](segmentation/segmentation_metrics.csv), [`segmentation/metrics.json`](segmentation/metrics.json)

## Eski model raporu (referans)

Eski model çıktılarındaki özet (farklı değerlendirme kümeleri; birebir kıyas değildir):

| Eski model | Özet |
|---|---|
| Sınıflandırıcı | Accuracy 0.9928 (691 örnek; Healthy / acerculus_olearius / olive_peacock_spot) |
| Segmentasyon (son epoch) | Box mAP50 ~0.900 · Box mAP50-95 ~0.730; Mask mAP50 ~0.901 · Mask mAP50-95 ~0.727 |

## Yöntem

- ONNX Runtime CPU üzerinde çalıştırıldı; yeni bağımlılık eklenmedi.
- Sınıflandırma: `classification_manifest.csv` içindeki `split == "test"` satırları; uygulamadaki
  `preprocess_for_classifier` (224×224, ImageNet normalizasyonu) ve softmax.
- Segmentasyon: 640 px letterbox; tüm adaylarda skor > {MAP_CONF}, sınıf başına kutu NMS
  (IoU {NMS_IOU}); proto maskeler mevcut pipeline mantığıyla orijinal boyuta taşındı. Box ve mask
  IoU ile greedy eşleştirme, 101 noktalı interpolasyonlu AP. Karışıklık matrisi güven ≥ {CONF_THR}
  tahminlerle piksel düzeyinde (arka plan / yaprak / lezyon).
- Görseller Pillow + OpenCV ile çizildi (matplotlib kullanılmadı).

## Yeniden üretme

```bash
PYTHONPATH=src .venv/bin/python validation/scripts/model_evaluation.py
```
"""
    (root_out / "README.md").write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models-dir", type=Path, default=ROOT / "models" / "onnx")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "training" / "data")
    parser.add_argument("--out", type=Path, default=ROOT / "validation" / "results" / "model_evaluation")
    args = parser.parse_args()

    out_root = args.out.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    clf = evaluate_classifier(args.models_dir.resolve(), args.data_dir.resolve() / "classification", out_root / "classifier")
    print(f"[siniflandirici] accuracy={clf['accuracy']:.4f} macro_f1={clf['macro_f1']:.4f}", flush=True)
    seg = evaluate_segmentation(args.models_dir.resolve(), args.data_dir.resolve() / "segmentation", out_root / "segmentation")
    print(f"[segmentasyon] box mAP50={seg['box']['map50']:.4f} mask mAP50={seg['mask']['map50']:.4f}", flush=True)
    write_report(out_root, clf, seg)
    print(f"Rapor hazir: {out_root / 'README.md'}")


if __name__ == "__main__":
    main()
