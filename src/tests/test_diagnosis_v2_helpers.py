import unittest
import numpy as np
from config.config_manager import get_config
from core.pipeline import OliveDiagnosisPipeline
from ui.diagnosis_v2_helpers import (
    MAX_PHOTOS, MAX_PHOTOS_WARNING, default_visual_mode, model_status_label,
    render_isolated_view, render_meta_line, render_overlay_view, render_probability_bars,
)


class TestDiagnosisV2Helpers(unittest.TestCase):
    def test_constants_and_default_visual_mode(self):
        self.assertEqual(MAX_PHOTOS, 5)
        self.assertIn("En fazla 5 fotoğraf", MAX_PHOTOS_WARNING)
        cfg = get_config()
        self.assertEqual(default_visual_mode(cfg),
                         "sensitive" if cfg.config.get("ui", {}).get("lesion_visual_mode") == "sensitive" else "balanced")

    def test_model_status_label(self):
        cfg = get_config()
        p = OliveDiagnosisPipeline.__new__(OliveDiagnosisPipeline)
        p.yolo_session = None
        p.classifier_session = None
        self.assertEqual(model_status_label(cfg, p), "Modeller ilk analizde yüklenecek")
        p.yolo_session = object()
        p.classifier_session = object()
        self.assertEqual(model_status_label(cfg, p), "Modeller hazır")

    def test_probability_bars_content_and_clamping(self):
        html = render_probability_bars({"healthy": 0.1, "mite": 0.2, "peacock": 99.7})
        for text in ("Sağlıklı", "Pas Akarı", "Halkalı Leke", "%0.1", "%0.2", "%99.7"):
            self.assertIn(text, html)
        clamped = render_probability_bars({"healthy": -5, "mite": 150, "peacock": 0})
        self.assertIn("%0.0", clamped)
        self.assertIn("%100.0", clamped)

    def test_meta_line(self):
        result = {"severity": 0.5, "leaf_confidence": 90.0, "detected_leaf_count": 2}
        line = render_meta_line(result)
        self.assertIn("Lezyon oranı: %0.5", line)
        self.assertIn("Yaprak güveni: %90.0", line)
        self.assertIn("Tespit edilen yaprak: 2", line)

    def test_isolated_view_full_frame_black_background(self):
        img = np.full((20, 20, 3), (40, 160, 40), np.uint8)
        img[9:11, 9:11] = (30, 30, 220)
        mask = np.zeros((20, 20), np.uint8)
        mask[5:15, 5:15] = 255
        out = render_isolated_view(img, [{"index": 1, "mask": mask}])
        self.assertTrue(np.all(out[0, 0] == 0))
        self.assertTrue(np.array_equal(out[10, 10], img[10, 10]))
        self.assertTrue(np.all(render_isolated_view(img, []) == 0))

    def test_overlay_view_uses_visual_lesion_mask(self):
        img = np.full((20, 20, 3), 255, np.uint8)
        mask = np.zeros((20, 20), np.uint8)
        mask[2:18, 2:18] = 255
        lesion = np.zeros((20, 20), np.uint8)
        lesion[8:12, 8:12] = 255
        result = {
            "leaves": [{"index": 1, "bbox": (2, 2, 16, 16), "mask": mask}],
            "lesion_visual_mask": lesion, "lesion_mask": np.zeros((20, 20), np.uint8),
            "primary_index": 1,
        }
        out = render_overlay_view(img, result)
        self.assertEqual(out.shape, img.shape)
        self.assertFalse(np.array_equal(out, img))


if __name__ == "__main__":
    unittest.main()
