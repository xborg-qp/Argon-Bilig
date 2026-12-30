"""
Argon-bilig — Çift Kademeli ONNX Çıkarım Boru Hattı (Inference Pipeline)
Sorumluluk: YOLOv8-seg (Segmentasyon) + EfficientNet-B0 (Sınıflandırma)
modellerini GPU/CPU üzerinde senkronize çalıştırır ve teşhis üretir.
"""

from __future__ import annotations

import logging
from typing import Any

import cv2
import numpy as np

from config.config_manager import ConfigManager, get_config
from core.cv_engine import (
    calculate_severity,
    extract_polygon_and_area,
    fill_mask_holes,
    isolate_background,
    letterbox_image,
    preprocess_for_classifier,
)
from core.model_downloader import check_execution_providers, ensure_models_downloaded
from core.selection import select_primary_result  # noqa: F401 — geriye uyumlu dışa aktarım

logger = logging.getLogger(__name__)


def non_max_suppression(
    candidates: list[tuple[int, float]],
    box_tensor: np.ndarray,
    iou_threshold: float = 0.5,
) -> list[tuple[int, float]]:
    """Aynı yaprağın çoklu tahminlerini IoU tabanlı eleme ile tekilleştirir."""
    kept: list[tuple[int, float]] = []

    for idx, score in candidates:
        cx, cy, w, h = box_tensor[0:4, idx]
        x1, y1 = cx - w / 2, cy - h / 2
        x2, y2 = cx + w / 2, cy + h / 2
        area = max(0.0, float(w)) * max(0.0, float(h))
        suppress = False

        for kept_idx, _ in kept:
            kcx, kcy, kw, kh = box_tensor[0:4, kept_idx]
            kx1, ky1 = kcx - kw / 2, kcy - kh / 2
            kx2, ky2 = kcx + kw / 2, kcy + kh / 2

            inter_w = max(0.0, min(float(x2), float(kx2)) - max(float(x1), float(kx1)))
            inter_h = max(0.0, min(float(y2), float(ky2)) - max(float(y1), float(ky1)))
            intersection = inter_w * inter_h
            union = area + max(0.0, float(kw)) * max(0.0, float(kh)) - intersection
            iou = intersection / union if union > 0 else 0.0

            if iou > iou_threshold:
                suppress = True
                break

        if not suppress:
            kept.append((idx, score))

    return kept


class OliveDiagnosisPipeline:
    """Argon-bilig Çift Kademeli Teşhis Orkestratörü."""

    def __init__(self, cfg: ConfigManager | None = None):
        self.cfg = cfg or get_config()
        self.yolo_session = None
        self.classifier_session = None
        self.providers: list[str] = []
        self.hardware_status: str = ""
        self._initialized = False

    def initialize_sessions(self) -> None:
        """Modelleri doğrular, oturumları GPU/CPU sağlayıcılarıyla başlatır."""
        import onnxruntime as ort

        cfg = self.cfg
        ensure_models_downloaded(cfg)

        hf_cfg = cfg.huggingface_config
        models_dir = cfg.models_dir()
        yolo_path = models_dir / hf_cfg.get("yolo_filename", "yolov8_seg.onnx")
        clf_path = models_dir / hf_cfg.get(
            "classifier_filename", "efficientnet.onnx"
        )

        self.providers, self.hardware_status = check_execution_providers(cfg)
        logger.info("Donanım: %s", self.hardware_status)

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = (
            ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        )

        logger.info("YOLOv8-seg yükleniyor: %s...", yolo_path.name)
        self.yolo_session = ort.InferenceSession(
            str(yolo_path),
            sess_options=sess_options,
            providers=self.providers,
        )

        logger.info("Sınıflandırıcı yükleniyor: %s...", clf_path.name)
        self.classifier_session = ort.InferenceSession(
            str(clf_path),
            sess_options=sess_options,
            providers=self.providers,
        )

        self._initialized = True
        logger.info("Çift model çıkarım hattı hazır.")

    def _ensure_ready(self) -> None:
        if not self._initialized:
            self.initialize_sessions()

    def _preprocess_yolo_tensor(self, letterbox_img: np.ndarray) -> np.ndarray:
        """640x640 BGR görüntüyü [1, 3, 640, 640] float32 tensöre dönüştürür."""
        rgb = cv2.cvtColor(letterbox_img, cv2.COLOR_BGR2RGB).astype(np.float32)
        rgb /= 255.0
        tensor = np.transpose(rgb, (2, 0, 1))
        tensor = np.expand_dims(tensor, axis=0)
        return tensor

    def _compute_proto_mask(
        self,
        proto: np.ndarray,
        coeffs: np.ndarray,
        cx: float,
        cy: float,
        w: float,
        h: float,
        proto_size: int = 160,
    ) -> np.ndarray:
        """32 katsayı ve prototip maskelerden lezyon/yaprak maskesi üretir."""
        logits = np.sum(coeffs[:, None, None] * proto, axis=0)
        prob = 1.0 / (1.0 + np.exp(-logits))
        binary_mask = (prob > 0.5).astype(np.uint8) * 255

        x_min = max(0, int(cx - w / 2))
        x_max = min(proto_size, int(cx + w / 2))
        y_min = max(0, int(cy - h / 2))
        y_max = min(proto_size, int(cy + h / 2))

        bbox_mask = np.zeros((proto_size, proto_size), dtype=np.uint8)
        bbox_mask[y_min:y_max, x_min:x_max] = 255

        return cv2.bitwise_and(binary_mask, bbox_mask)

    def _mask_160_to_original(
        self, mask_160: np.ndarray, lbox_meta: dict[str, Any]
    ) -> np.ndarray:
        """160x160 prototip maskesini letterbox geri alarak orijinal boyuta taşır."""
        target_size = lbox_meta["target_size"]
        pad_x = lbox_meta["pad_x"]
        pad_y = lbox_meta["pad_y"]
        scaled_w = lbox_meta["scaled_w"]
        scaled_h = lbox_meta["scaled_h"]
        orig_w = lbox_meta["orig_w"]
        orig_h = lbox_meta["orig_h"]

        upscaled = cv2.resize(
            mask_160, (target_size, target_size), interpolation=cv2.INTER_NEAREST
        )
        crop = upscaled[pad_y : pad_y + scaled_h, pad_x : pad_x + scaled_w]
        return cv2.resize(crop, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)

    def _parse_yolo_output(
        self,
        outputs: list[np.ndarray],
        lbox_meta: dict[str, Any],
        lesion_visual_mode: str = "balanced",
    ) -> dict[str, Any]:
        """YOLOv8-seg tensör çıktılarını çözümler; her yaprağı ayrı maskeler.

        ``lesion_visual_mode`` yalnızca kırmızı gösterimi etkiler:
        ``balanced`` (varsayılan) daha az yanlış kırmızı üretir, ``sensitive``
        daha düşük eşikle daha çok lezyon gösterir.
        """
        box_tensor = None
        proto_tensor = None

        for out in outputs:
            if out.ndim == 3:
                box_tensor = out[0]  # [38, 8400]
            elif out.ndim == 4:
                proto_tensor = out[0]  # [32, 160, 160]

        if box_tensor is None or proto_tensor is None:
            raise ValueError("YOLOv8-seg model çıktı tensörleri geçersiz.")

        cfg = getattr(self, "cfg", None) or get_config()
        proto_size = cfg.pipeline_config.get("proto_size", 160)
        max_leaves = int(cfg.pipeline_config.get("max_leaves", 5))
        th = cfg.thresholds
        leaf_th = th.get("leaf_confidence", 0.30)
        lesion_th = th.get("lesion_confidence", 0.22)
        if lesion_visual_mode == "balanced":
            lesion_visual_th = th.get("lesion_visual_confidence", 0.22)
        elif lesion_visual_mode == "sensitive":
            lesion_visual_th = th.get("lesion_visual_confidence_sensitive", 0.12)
        else:
            raise ValueError(
                f"Geçersiz lezyon görselleştirme modu: {lesion_visual_mode!r}. "
                "Beklenen: 'balanced' veya 'sensitive'."
            )
        lesion_scan_th = min(lesion_th, lesion_visual_th)

        num_predictions = box_tensor.shape[1]

        leaf_candidates: list[tuple[int, float]] = []
        lesion_candidates: list[tuple[int, float]] = []
        lesion_visual_candidates: list[tuple[int, float]] = []

        for i in range(num_predictions):
            leaf_score = float(box_tensor[4, i])
            lesion_score = float(box_tensor[5, i])

            if leaf_score > leaf_th:
                leaf_candidates.append((i, leaf_score))
            if lesion_score > lesion_th:
                lesion_candidates.append((i, lesion_score))
            if lesion_score > lesion_scan_th:
                lesion_visual_candidates.append((i, lesion_score))

        leaf_candidates.sort(key=lambda x: x[1], reverse=True)
        lesion_candidates.sort(key=lambda x: x[1], reverse=True)
        lesion_visual_candidates.sort(key=lambda x: x[1], reverse=True)

        leaf_candidates = non_max_suppression(leaf_candidates, box_tensor)
        detected_leaf_count = len(leaf_candidates)

        leaves: list[dict[str, Any]] = []
        for idx, score in leaf_candidates:
            coeffs = box_tensor[6:38, idx]
            cx, cy, w, h = box_tensor[0:4, idx] / 4.0
            mask_160 = self._compute_proto_mask(
                proto_tensor, coeffs, cx, cy, w, h, proto_size
            )
            mask_orig = self._mask_160_to_original(mask_160, lbox_meta)
            x, y, bw, bh = cv2.boundingRect(mask_orig)
            area = float(cv2.countNonZero(mask_orig))
            if bw < 2 or bh < 2 or area <= 0.0:
                continue
            leaves.append(
                {
                    "index": 0,
                    "mask": mask_orig,
                    "bbox": (int(x), int(y), int(bw), int(bh)),
                    "score": score,
                    "area": area,
                    "lesion_confidence": 0.0,
                }
            )

        leaves.sort(key=lambda leaf: leaf["area"], reverse=True)
        leaves = leaves[:max_leaves]
        for number, leaf in enumerate(leaves, start=1):
            leaf["index"] = number

        orig_h = lbox_meta["orig_h"]
        orig_w = lbox_meta["orig_w"]

        lesion_mask = np.zeros((orig_h, orig_w), dtype=np.uint8)
        lesion_orig_masks: list[tuple[np.ndarray, float]] = []
        for idx, score in lesion_candidates[:15]:
            coeffs = box_tensor[6:38, idx]
            cx, cy, w, h = box_tensor[0:4, idx] / 4.0
            mask_160 = self._compute_proto_mask(
                proto_tensor, coeffs, cx, cy, w, h, proto_size
            )
            lesion_orig = self._mask_160_to_original(mask_160, lbox_meta)
            lesion_mask = cv2.bitwise_or(lesion_mask, lesion_orig)
            lesion_orig_masks.append((lesion_orig, score))

        lesion_visual_mask = lesion_mask.copy()
        for idx, _ in lesion_visual_candidates[:15]:
            coeffs = box_tensor[6:38, idx]
            cx, cy, w, h = box_tensor[0:4, idx] / 4.0
            mask_160 = self._compute_proto_mask(
                proto_tensor, coeffs, cx, cy, w, h, proto_size
            )
            lesion_visual_mask = cv2.bitwise_or(
                lesion_visual_mask, self._mask_160_to_original(mask_160, lbox_meta)
            )

        # Her yaprak için deliksiz birleşik maske: leaf | lesion | visual,
        # bbox 8 px genişletilip flood-fill ile delikler kapatılır.
        leaf_mask = np.zeros((orig_h, orig_w), dtype=np.uint8)
        for leaf in leaves:
            lx, ly, lw, lh = leaf["bbox"]
            x0, y0 = max(0, lx - 8), max(0, ly - 8)
            x1, y1 = min(orig_w, lx + lw + 8), min(orig_h, ly + lh + 8)
            local = np.zeros((orig_h, orig_w), dtype=np.uint8)
            local[y0:y1, x0:x1] = (
                leaf["mask"][y0:y1, x0:x1]
                | lesion_mask[y0:y1, x0:x1]
                | lesion_visual_mask[y0:y1, x0:x1]
            )
            filled = fill_mask_holes(local)
            leaf["mask"] = filled
            leaf["area"] = float(cv2.countNonZero(filled))
            leaf_mask = cv2.bitwise_or(leaf_mask, filled)

        for lesion_orig, score in lesion_orig_masks:
            lesion_conf = round(score * 100, 1)
            for leaf in leaves:
                if leaf["lesion_confidence"] >= lesion_conf:
                    continue
                lx, ly, lw, lh = leaf["bbox"]
                overlap = cv2.bitwise_and(
                    lesion_orig[ly : ly + lh, lx : lx + lw],
                    leaf["mask"][ly : ly + lh, lx : lx + lw],
                )
                if np.any(overlap):
                    leaf["lesion_confidence"] = lesion_conf

        has_lesion = bool(lesion_candidates) and bool(np.any(lesion_mask == 255))

        leaf_poly, leaf_area = extract_polygon_and_area(leaf_mask)
        lesion_in_leaf = cv2.bitwise_and(lesion_mask, leaf_mask)
        lesion_poly, lesion_area = (
            extract_polygon_and_area(lesion_in_leaf) if has_lesion else ([], 0.0)
        )
        severity_ratio = calculate_severity(leaf_area, lesion_area)

        return {
            "has_lesion": has_lesion,
            "leaf_confidence": (
                round(leaf_candidates[0][1] * 100, 1) if leaf_candidates else 0.0
            ),
            "lesion_confidence": (
                round(lesion_candidates[0][1] * 100, 1) if lesion_candidates else 0.0
            ),
            "severity_ratio": severity_ratio,
            "leaf_mask": leaf_mask,
            "lesion_mask": lesion_mask,
            "lesion_visual_mask": lesion_visual_mask,
            "leaf_polygon": leaf_poly,
            "lesion_polygon": lesion_poly,
            "leaves": leaves,
            "detected_leaf_count": detected_leaf_count,
        }

    def _execute_efficientnet(
        self, isolated_leaf: np.ndarray, yolo_res: dict[str, Any]
    ) -> dict[str, Any]:
        """İzole edilmiş yaprağı EfficientNet ile sınıflandırır ve akıllı füzyon uygular."""
        if self.classifier_session is None:
            raise RuntimeError("Sınıflandırıcı oturumu aktif değil.")

        tensor = preprocess_for_classifier(isolated_leaf, target_size=224)
        input_name = self.classifier_session.get_inputs()[0].name

        outputs = self.classifier_session.run(None, {input_name: tensor})
        logits = outputs[0][0]

        exp_logits = np.exp(logits - np.max(logits))
        probs = (exp_logits / np.sum(exp_logits)) * 100.0

        p_healthy = float(probs[0])
        p_mite = float(probs[1])
        p_peacock = float(probs[2])

        th = self.cfg.thresholds
        fusion_lesion_th = th.get("fusion_lesion_conf", 35.0)
        fusion_sev_th = th.get("fusion_severity_ratio", 0.50)

        if yolo_res["has_lesion"] and (
            yolo_res["severity_ratio"] >= fusion_sev_th
            or yolo_res["lesion_confidence"] >= fusion_lesion_th
        ):
            lesion_conf = yolo_res["lesion_confidence"]
            p_peacock = max(p_peacock, lesion_conf)
            remaining = max(0.1, 100.0 - p_peacock)
            sub_sum = (p_healthy + p_mite) or 1.0
            p_healthy = (p_healthy / sub_sum) * remaining
            p_mite = (p_mite / sub_sum) * remaining

        total_p = (p_healthy + p_mite + p_peacock) or 1.0
        p_healthy = round((p_healthy / total_p) * 100.0, 1)
        p_mite = round((p_mite / total_p) * 100.0, 1)
        p_peacock = round((p_peacock / total_p) * 100.0, 1)

        classes_cfg = self.cfg.classes
        if p_peacock >= p_mite and p_peacock >= p_healthy:
            winning_type = "peacock"
            winning_conf = p_peacock
        elif p_mite >= p_peacock and p_mite >= p_healthy:
            winning_type = "mite"
            winning_conf = p_mite
        else:
            winning_type = "healthy"
            winning_conf = p_healthy

        winning_title = classes_cfg.get(winning_type, winning_type)
        guidance = self.cfg.guidance_for(winning_type)

        return {
            "disease": winning_title,
            "type": winning_type,
            "confidence": winning_conf,
            "guidance": {
                "title": guidance.get("title", winning_title),
                "cultural": guidance.get("cultural", ""),
                "redirect": guidance.get("redirect", ""),
                "disclaimer": guidance.get("disclaimer", ""),
            },
            "probabilities": {
                "peacock": p_peacock,
                "mite": p_mite,
                "healthy": p_healthy,
            },
        }

    def _no_leaf_result(self, image: np.ndarray) -> dict[str, Any]:
        """Yaprak bulunamadığında güvenli sonuç döndürür."""
        height, width = image.shape[:2]
        return {
            "disease": "Yaprak algılanamadı",
            "type": "unknown",
            "confidence": 0.0,
            "guidance": {
                "title": "Yaprak algılanamadı",
                "cultural": "",
                "redirect": "",
                "disclaimer": "",
            },
            "probabilities": {"peacock": 0.0, "mite": 0.0, "healthy": 0.0},
            "severity": 0.0,
            "leaf_confidence": 0.0,
            "lesion_confidence": 0.0,
            "leaf_polygon": [],
            "lesion_polygon": [],
            "isolated_leaf": image.copy(),
            "leaf_mask": np.zeros((height, width), dtype=np.uint8),
            "lesion_mask": np.zeros((height, width), dtype=np.uint8),
            "lesion_visual_mask": np.zeros((height, width), dtype=np.uint8),
            "leaves": [],
            "leaf_results": [],
            "detected_leaf_count": 0,
        }

    def _classify_leaves(
        self, image: np.ndarray, yolo_res: dict[str, Any]
    ) -> list[dict[str, Any]]:
        """Her yaprağı deliksiz birleşik maske ve zemin izolasyonuyla ayrı sınıflandırır."""
        lesion_mask = yolo_res.get("lesion_mask")
        results: list[dict[str, Any]] = []

        for leaf in yolo_res.get("leaves", []):
            x, y, w, h = leaf["bbox"]
            crop = image[y : y + h, x : x + w]
            mask_crop = leaf["mask"][y : y + h, x : x + w]

            if crop.size == 0 or not np.any(mask_crop == 255):
                continue

            isolated = isolate_background(crop, mask_crop)
            leaf_area = float(cv2.countNonZero(mask_crop))

            lesion_area = 0.0
            if lesion_mask is not None:
                lesion_crop = lesion_mask[y : y + h, x : x + w]
                lesion_in_leaf = cv2.bitwise_and(lesion_crop, mask_crop)
                lesion_area = float(cv2.countNonZero(lesion_in_leaf))

            severity = calculate_severity(leaf_area, lesion_area)
            has_lesion = lesion_area > 0.0
            leaf_yolo = {
                "has_lesion": has_lesion,
                "severity_ratio": severity,
                "lesion_confidence": (
                    float(leaf.get("lesion_confidence", 0.0)) if has_lesion else 0.0
                ),
            }

            eff_res = self._execute_efficientnet(isolated, leaf_yolo)
            results.append(
                {
                    **eff_res,
                    "index": leaf["index"],
                    "bbox": leaf["bbox"],
                    "severity": severity,
                    "has_lesion": has_lesion,
                    "isolated_leaf": isolated,
                }
            )

        return results

    def diagnose(
        self,
        image: np.ndarray,
        progress_callback: Any | None = None,
        lesion_visual_mode: str = "balanced",
    ) -> dict[str, Any]:
        """Tek bir görüntü üzerinde tam teşhis döngüsünü koşturur.

        ``lesion_visual_mode`` yalnızca kırmızı lezyon gösterimini etkiler;
        teşhis ve karar füzyonu değişmez.
        """
        self._ensure_ready()
        if self.yolo_session is None:
            raise RuntimeError("YOLOv8-seg oturumu aktif değil.")

        lbox_img, lbox_meta = letterbox_image(image, target_size=640)

        yolo_input_tensor = self._preprocess_yolo_tensor(lbox_img)
        input_name = self.yolo_session.get_inputs()[0].name
        yolo_outputs = self.yolo_session.run(None, {input_name: yolo_input_tensor})

        yolo_res = self._parse_yolo_output(
            yolo_outputs, lbox_meta, lesion_visual_mode=lesion_visual_mode
        )
        if progress_callback:
            progress_callback("segment")

        leaves = yolo_res.get("leaves", [])
        if not leaves:
            if progress_callback:
                progress_callback("finalize")
            return self._no_leaf_result(image)

        if progress_callback:
            progress_callback("classify")
        leaf_results = self._classify_leaves(image, yolo_res)
        if not leaf_results:
            if progress_callback:
                progress_callback("finalize")
            return self._no_leaf_result(image)

        primary = select_primary_result(leaf_results)
        if progress_callback:
            progress_callback("finalize")

        return {
            "disease": primary["disease"],
            "type": primary["type"],
            "confidence": primary["confidence"],
            "guidance": primary.get("guidance", {}),
            "probabilities": primary.get("probabilities", {}),
            "severity": primary["severity"],
            "leaf_confidence": yolo_res["leaf_confidence"],
            "lesion_confidence": yolo_res["lesion_confidence"],
            "leaf_polygon": yolo_res["leaf_polygon"],
            "lesion_polygon": yolo_res["lesion_polygon"],
            "isolated_leaf": primary.get("isolated_leaf", image.copy()),
            "leaf_mask": yolo_res["leaf_mask"],
            "lesion_mask": yolo_res["lesion_mask"],
            "lesion_visual_mask": yolo_res["lesion_visual_mask"],
            "primary_index": int(primary.get("index", 0)),
            "leaves": leaves,
            "leaf_results": leaf_results,
            "detected_leaf_count": yolo_res.get("detected_leaf_count", len(leaves)),
        }


_pipeline: OliveDiagnosisPipeline | None = None


def get_pipeline(cfg: ConfigManager | None = None) -> OliveDiagnosisPipeline:
    """Pipeline örneğini ilk çağrıda oluşturur ve önbellekten döndürür."""
    global _pipeline
    if cfg is not None:
        if _pipeline is None or _pipeline.cfg is not cfg:
            _pipeline = OliveDiagnosisPipeline(cfg)
        return _pipeline
    if _pipeline is None:
        _pipeline = OliveDiagnosisPipeline(get_config())
    return _pipeline
