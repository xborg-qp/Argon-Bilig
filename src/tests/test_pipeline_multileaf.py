import unittest

import cv2
import numpy as np

from config.config_manager import get_config
from core.pipeline import OliveDiagnosisPipeline, get_pipeline, select_primary_result


class _StubClassifier:
    """Sabit logit döndüren, ONNX oturumu yerine geçen test çifti."""

    def __init__(self, logits):
        self._logits = np.asarray(logits, dtype=np.float32)
        self._input = type("Input", (), {"name": "input"})()

    def get_inputs(self):
        return [self._input]

    def run(self, _outputs, _feed):
        return [self._logits[None, :]]


def _leaf_result(dtype, severity, conf):
    return {"type": dtype, "severity": severity, "confidence": conf}


def _full_mask(bbox):
    """Üretimdeki gibi tam görüntü boyutunda, bbox bölgesi dolu maske."""
    x, y, w, h = bbox
    mask = np.zeros((30, 30), np.uint8)
    mask[y : y + h, x : x + w] = 255
    return mask


class TestMultiLeaf(unittest.TestCase):
    def test_select_prefers_diseased_over_healthy(self):
        out = select_primary_result(
            [
                _leaf_result("healthy", 0.0, 99.0),
                _leaf_result("peacock", 3.0, 60.0),
            ]
        )
        self.assertEqual(out["type"], "peacock")

    def test_select_prefers_higher_severity(self):
        out = select_primary_result(
            [
                _leaf_result("mite", 5.0, 80.0),
                _leaf_result("peacock", 12.0, 55.0),
            ]
        )
        self.assertEqual(out["type"], "peacock")

    def test_parse_returns_two_leaf_instances(self):
        proto = np.zeros((32, 160, 160), np.float32)
        box = np.zeros((38, 2), np.float32)
        proto[0, 20:60, 20:60] = 1.0
        proto[0, 100:140, 100:140] = 1.0
        box[4, :] = 0.9
        box[0, 0], box[1, 0], box[2, 0], box[3, 0] = 160, 160, 160, 160
        box[0, 1], box[1, 1], box[2, 1], box[3, 1] = 480, 480, 160, 160
        box[6, :] = 10.0  # coeffs[0]
        p = OliveDiagnosisPipeline.__new__(OliveDiagnosisPipeline)
        meta = {
            "orig_w": 160,
            "orig_h": 160,
            "scaled_w": 640,
            "scaled_h": 640,
            "pad_x": 0,
            "pad_y": 0,
            "scale": 4.0,
            "target_size": 640,
        }
        out = p._parse_yolo_output([box[None], proto[None]], meta)
        self.assertEqual(len(out["leaves"]), 2)
        self.assertEqual(int(out["leaf_mask"].max()), 255)

    def test_overlapping_predictions_collapse_to_one_leaf(self):
        proto = np.zeros((32, 160, 160), np.float32)
        box = np.zeros((38, 2), np.float32)
        proto[0, 20:60, 20:60] = 1.0
        box[4, :] = [0.9, 0.8]
        box[0, 0], box[1, 0], box[2, 0], box[3, 0] = 160, 160, 160, 160
        box[0, 1], box[1, 1], box[2, 1], box[3, 1] = 164, 162, 160, 160
        box[6, :] = 10.0
        p = OliveDiagnosisPipeline.__new__(OliveDiagnosisPipeline)
        meta = {
            "orig_w": 160,
            "orig_h": 160,
            "scaled_w": 640,
            "scaled_h": 640,
            "pad_x": 0,
            "pad_y": 0,
            "scale": 4.0,
            "target_size": 640,
        }
        out = p._parse_yolo_output([box[None], proto[None]], meta)
        self.assertEqual(len(out["leaves"]), 1)

    def _low_conf_lesion_output(self, **kwargs):
        proto = np.zeros((32, 160, 160), np.float32)
        box = np.zeros((38, 2), np.float32)
        proto[0, 20:60, 20:60] = 1.0
        box[4, 0] = 0.9  # leaf
        box[5, 0] = 0.15  # lesion: below decision threshold, below balanced visual threshold
        box[0, 0], box[1, 0], box[2, 0], box[3, 0] = 160, 160, 160, 160
        box[6, 0] = 10.0
        p = OliveDiagnosisPipeline.__new__(OliveDiagnosisPipeline)
        meta = {
            "orig_w": 160,
            "orig_h": 160,
            "scaled_w": 640,
            "scaled_h": 640,
            "pad_x": 0,
            "pad_y": 0,
            "scale": 4.0,
            "target_size": 640,
        }
        return p._parse_yolo_output([box[None], proto[None]], meta, **kwargs)

    def test_low_confidence_lesion_hidden_in_balanced_mode(self):
        out = self._low_conf_lesion_output()
        self.assertFalse(out["has_lesion"])
        self.assertEqual(int(out["lesion_mask"].max()), 0)
        self.assertEqual(int(out["lesion_visual_mask"].max()), 0)

    def test_low_confidence_lesion_shown_in_sensitive_mode(self):
        out = self._low_conf_lesion_output(lesion_visual_mode="sensitive")
        self.assertFalse(out["has_lesion"])
        self.assertEqual(int(out["lesion_mask"].max()), 0)
        self.assertEqual(int(out["lesion_visual_mask"].max()), 255)

    def test_invalid_lesion_visual_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            self._low_conf_lesion_output(lesion_visual_mode="turbo")

    def test_parse_assigns_lesion_conf_only_to_overlapping_leaf(self):
        proto = np.zeros((32, 160, 160), np.float32)
        box = np.zeros((38, 3), np.float32)
        proto[0, 20:60, 20:60] = 10.0  # leaf 1
        proto[1, 100:140, 100:140] = 10.0  # leaf 2

        for i, (cx, cy) in enumerate(((160, 160), (480, 480))):
            box[4, i] = 0.9
            box[0, i], box[1, i], box[2, i], box[3, i] = cx, cy, 160, 160
            box[6 + i, i] = 10.0

        # Lezyon yalnızca birinci yaprağın üzerinde.
        box[5, 2] = 0.9
        box[0, 2], box[1, 2], box[2, 2], box[3, 2] = 160, 160, 160, 160
        box[6, 2] = 10.0

        p = OliveDiagnosisPipeline.__new__(OliveDiagnosisPipeline)
        meta = {
            "orig_w": 160,
            "orig_h": 160,
            "scaled_w": 640,
            "scaled_h": 640,
            "pad_x": 0,
            "pad_y": 0,
            "scale": 4.0,
            "target_size": 640,
        }
        out = p._parse_yolo_output([box[None], proto[None]], meta)
        by_bbox = sorted(out["leaves"], key=lambda leaf: leaf["bbox"][0])
        self.assertGreater(by_bbox[0]["lesion_confidence"], 0.0)
        self.assertEqual(by_bbox[1]["lesion_confidence"], 0.0)

    def test_visual_lesion_mask_is_not_clipped_by_leaf_mask(self):
        proto = np.zeros((32, 160, 160), np.float32)
        box = np.zeros((38, 2), np.float32)
        proto[0, 40:60, 40:60] = 10.0
        box[4, 0] = 0.9
        box[0, 0], box[1, 0], box[2, 0], box[3, 0] = 200, 200, 80, 80
        box[6, 0] = 10.0

        # Görsel lezyon adayı yapraktan daha geniş bir alanı kaplar.
        proto[1, 20:100, 20:100] = 10.0
        box[5, 1] = 0.9
        box[0, 1], box[1, 1], box[2, 1], box[3, 1] = 240, 240, 320, 320
        box[7, 1] = 10.0

        p = OliveDiagnosisPipeline.__new__(OliveDiagnosisPipeline)
        meta = {
            "orig_w": 640,
            "orig_h": 640,
            "scaled_w": 640,
            "scaled_h": 640,
            "pad_x": 0,
            "pad_y": 0,
            "scale": 1.0,
            "target_size": 640,
        }
        out = p._parse_yolo_output([box[None], proto[None]], meta)
        outside_leaf = cv2.bitwise_and(
            out["lesion_visual_mask"], cv2.bitwise_not(out["leaf_mask"])
        )
        self.assertEqual(int(out["lesion_visual_mask"].max()), 255)
        self.assertGreater(int(outside_leaf.max()), 0)

    def test_leaf_mask_fills_lesion_hole_and_lesion_confidence(self):
        proto = np.zeros((32, 160, 160), np.float32)
        box = np.zeros((38, 2), np.float32)
        proto[0, 20:60, 20:60] = 10.0
        proto[0, 35:45, 35:45] = 0.0          # yaprak maskesinde delik
        proto[1, 35:45, 35:45] = 10.0         # delik lezyon maskesiyle dolu
        box[4, 0] = 0.9                        # yaprak adayı
        box[0:4, 0] = (160, 160, 160, 160)
        box[6, 0] = 10.0
        box[5, 1] = 0.9                        # lezyon adayı
        box[0:4, 1] = (160, 160, 160, 160)
        box[7, 1] = 10.0
        p = OliveDiagnosisPipeline.__new__(OliveDiagnosisPipeline)
        meta = {
            "orig_w": 160, "orig_h": 160, "scaled_w": 640, "scaled_h": 640,
            "pad_x": 0, "pad_y": 0, "scale": 4.0, "target_size": 640,
        }
        out = p._parse_yolo_output([box[None], proto[None]], meta)
        leaf = out["leaves"][0]
        self.assertEqual(int(leaf["mask"][40, 40]), 255)
        self.assertEqual(int(out["lesion_mask"][40, 40]), 255)
        self.assertEqual(leaf["lesion_confidence"], 90.0)

    def test_leaf_fusion_uses_local_lesion_confidence(self):
        p = OliveDiagnosisPipeline.__new__(OliveDiagnosisPipeline)
        original = p._execute_efficientnet
        captured = []
        p._execute_efficientnet = lambda img, yr: (
            captured.append(yr)
            or {
                "disease": "Sağlıklı",
                "type": "healthy",
                "confidence": 90.0,
                "probabilities": {},
                "guidance": {},
            }
        )
        try:
            lesion = np.zeros((30, 30), np.uint8)
            lesion[0:10, 0:10] = 255
            yolo = {
                "leaves": [
                    {
                        "index": 1,
                        "bbox": (0, 0, 10, 10),
                        "mask": _full_mask((0, 0, 10, 10)),
                        "score": 0.9,
                        "area": 100.0,
                        "lesion_confidence": 12.5,
                    },
                    {
                        "index": 2,
                        "bbox": (20, 0, 10, 10),
                        "mask": _full_mask((20, 0, 10, 10)),
                        "score": 0.8,
                        "area": 100.0,
                        "lesion_confidence": 0.0,
                    },
                ],
                "lesion_mask": lesion,
                "lesion_confidence": 99.0,
            }
            p._classify_leaves(np.zeros((30, 30, 3), np.uint8), yolo)
            self.assertEqual(captured[0]["lesion_confidence"], 12.5)
            self.assertEqual(captured[1]["lesion_confidence"], 0.0)
        finally:
            p._execute_efficientnet = original

    def test_more_than_five_leaves_reports_detected_count(self):
        proto = np.zeros((32, 160, 160), np.float32)
        box = np.zeros((38, 7), np.float32)
        origins = [(8, 8), (40, 8), (72, 8), (104, 8), (8, 40), (40, 40), (72, 40)]
        for i, (x0, y0) in enumerate(origins):
            proto[0, y0 : y0 + 8, x0 : x0 + 8] = 1.0
            box[4, i] = 0.9
            box[0, i] = (x0 + 4) * 4
            box[1, i] = (y0 + 4) * 4
            box[2, i] = 8 * 4
            box[3, i] = 8 * 4
            box[6, i] = 10.0
        p = OliveDiagnosisPipeline.__new__(OliveDiagnosisPipeline)
        meta = {
            "orig_w": 640,
            "orig_h": 640,
            "scaled_w": 640,
            "scaled_h": 640,
            "pad_x": 0,
            "pad_y": 0,
            "scale": 1.0,
            "target_size": 640,
        }
        out = p._parse_yolo_output([box[None], proto[None]], meta)
        self.assertEqual(out["detected_leaf_count"], 7)
        self.assertEqual(len(out["leaves"]), 5)

    def test_no_leaf_returns_safe_result(self):
        p = OliveDiagnosisPipeline.__new__(OliveDiagnosisPipeline)
        out = p._no_leaf_result(np.zeros((10, 10, 3), np.uint8))
        self.assertEqual(out["type"], "unknown")
        self.assertEqual(out["disease"], "Yaprak algılanamadı")
        self.assertEqual(out["leaf_results"], [])

    def test_classify_leaves_runs_once_per_leaf(self):
        p = OliveDiagnosisPipeline.__new__(OliveDiagnosisPipeline)
        original = p._execute_efficientnet
        calls = []
        p._execute_efficientnet = lambda img, yr: (
            calls.append(1)
            or {
                "disease": "Sağlıklı",
                "type": "healthy",
                "confidence": 90.0,
                "probabilities": {},
                "guidance": {},
            }
        )
        try:
            yolo = {
                "leaves": [
                    {
                        "index": 1,
                        "bbox": (0, 0, 10, 10),
                        "mask": _full_mask((0, 0, 10, 10)),
                        "score": 0.9,
                        "area": 100.0,
                    },
                    {
                        "index": 2,
                        "bbox": (20, 0, 10, 10),
                        "mask": _full_mask((20, 0, 10, 10)),
                        "score": 0.8,
                        "area": 100.0,
                    },
                ],
                "lesion_mask": np.zeros((30, 30), np.uint8),
                "lesion_confidence": 0.0,
            }
            image = np.zeros((30, 30, 3), np.uint8)
            out = p._classify_leaves(image, yolo)
            self.assertEqual(len(out), 2)
            self.assertEqual(len(calls), 2)
        finally:
            p._execute_efficientnet = original


    def test_get_pipeline_is_lazy_cached_and_uses_models_dir(self):
        p = get_pipeline()
        self.assertIs(get_pipeline(), p)
        self.assertEqual(get_config().models_dir().name, "onnx")
        self.assertEqual(p.cfg, get_config())


class TestClassifyFilledMask(unittest.TestCase):
    def test_isolated_crop_keeps_lesion_and_severity_uses_filled_mask(self):
        image = np.full((20, 20, 3), (40, 160, 40), np.uint8)
        image[8:12, 8:12] = (30, 30, 220)
        mask = np.zeros((20, 20), np.uint8)
        mask[2:18, 2:18] = 255
        lesion = np.zeros((20, 20), np.uint8)
        lesion[8:12, 8:12] = 255
        yolo_res = {
            "leaves": [{"index": 1, "bbox": (0, 0, 20, 20), "mask": mask,
                        "lesion_confidence": 90.0}],
            "lesion_mask": lesion,
        }
        p = OliveDiagnosisPipeline.__new__(OliveDiagnosisPipeline)
        captured = {}
        def fake_eff(isolated, leaf_yolo):
            captured["isolated"] = isolated
            captured["yolo"] = leaf_yolo
            return {"type": "peacock", "confidence": 99.0, "disease": "H",
                    "guidance": {}, "probabilities": {}}
        p._execute_efficientnet = fake_eff
        results = p._classify_leaves(image, yolo_res)
        self.assertEqual(results[0]["severity"], 6.2)  # 16 / 256 * 100 = 6.25 -> 6.2
        self.assertTrue(np.array_equal(captured["isolated"][10, 10], image[10, 10]))
        self.assertTrue(np.all(captured["isolated"][0, 0] == 0))
        self.assertEqual(captured["yolo"]["lesion_confidence"], 90.0)


if __name__ == "__main__":
    unittest.main()
