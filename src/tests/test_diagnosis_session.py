"""Teşhis sonucunun rerun ve yaprak değişiminde korunmasını doğrular."""

import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def _fake_image_bytes():
    img = np.full((120, 160, 3), (240, 240, 240), dtype=np.uint8)
    for x in (10, 85):
        cv2.rectangle(img, (x, 20), (x + 60, 100), (60, 140, 70), -1)
    cv2.circle(img, (40, 60), 8, (40, 40, 120), -1)
    ok, buf = cv2.imencode(".png", img)
    return buf.tobytes()


def _fake_diagnose(image, *args, **kwargs):
    h, w = image.shape[:2]
    mask1 = np.zeros((h, w), dtype=np.uint8)
    mask2 = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(mask1, (10, 20), (70, 100), 255, -1)
    cv2.rectangle(mask2, (85, 20), (145, 100), 255, -1)
    lesion = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(lesion, (40, 60), 8, 255, -1)
    probs = {"healthy": 0.1, "mite": 0.2, "peacock": 99.7}
    guidance = {
        "title": "Halkalı Leke",
        "cultural": "Taç içi havalanmayı artırın.",
        "redirect": "Tarım müdürlüğüne danışın.",
        "disclaimer": "Teşhis amaçlıdır.",
    }
    leaf_results = []
    for idx, bbox, mask in [(1, (10, 20, 61, 81), mask1), (2, (85, 20, 61, 81), mask2)]:
        leaf_results.append({
            "index": idx,
            "bbox": bbox,
            "disease": "Halkalı Leke",
            "type": "peacock",
            "confidence": 99.7,
            "severity": 0.5,
            "has_lesion": idx == 1,
            "probabilities": probs,
            "guidance": guidance,
            "isolated_leaf": image.copy(),
        })
    leaves = [
        {"index": idx, "bbox": bbox, "mask": mask, "area": float(np.count_nonzero(mask)),
         "lesion_confidence": 88.0 if idx == 1 else 0.0}
        for idx, bbox, mask in [(1, (10, 20, 61, 81), mask1), (2, (85, 20, 61, 81), mask2)]
    ]
    return {
        "type": "peacock",
        "disease": "Halkalı Leke",
        "confidence": 99.7,
        "guidance": guidance,
        "probabilities": probs,
        "primary_index": 1,
        "leaves": leaves,
        "leaf_results": leaf_results,
        "lesion_mask": lesion,
        "lesion_visual_mask": lesion,
        "isolated_leaf": image.copy(),
    }


class DiagnosisSessionTests(unittest.TestCase):
    def _app(self):
        at = AppTest.from_file(APP, default_timeout=120)
        at.run()
        at.file_uploader[0].set_value([("yaprak.png", _fake_image_bytes(), "image/png")])
        at.run()
        return at

    def test_switching_leaf_keeps_result_without_reanalysis(self):
        with patch("core.pipeline.OliveDiagnosisPipeline.diagnose", side_effect=_fake_diagnose) as mocked:
            at = self._app()
            at.button[0].click().run()
            leaf_radios = [r for r in at.radio if r.label == "Detaylı incelemek için yaprak"]
            self.assertEqual(len(leaf_radios), 1)
            self.assertEqual(len(at.image), 5)  # yükleme + tam overlay + 3 yaprak görünümü

            leaf_radios[0].set_value(2).run()
            self.assertFalse(at.exception)
            leaf_radios = [r for r in at.radio if r.label == "Detaylı incelemek için yaprak"]
            self.assertEqual(len(leaf_radios), 1, "Yaprak seçicisi kaybolmamalı")
            self.assertEqual(leaf_radios[0].value, 2, "Seçili yaprak korunmalı")
            self.assertEqual(len(at.image), 5)
            self.assertNotIn("Analiz için", " ".join(m.value for m in at.markdown))
            self.assertEqual(mocked.call_count, 1, "Yaprak değişimi yeniden analiz tetiklememeli")

    def test_reanalyze_preserves_selected_leaf(self):
        with patch("core.pipeline.OliveDiagnosisPipeline.diagnose", side_effect=_fake_diagnose) as mocked:
            at = self._app()
            at.button[0].click().run()
            leaf_radio = [r for r in at.radio if r.label == "Detaylı incelemek için yaprak"][0]
            leaf_radio.set_value(2).run()
            at.button[0].click().run()
            leaf_radios = [r for r in at.radio if r.label == "Detaylı incelemek için yaprak"]
            self.assertEqual(leaf_radios[0].value, 2, "Yeniden analiz seçili yaprağı sıfırlamamalı")
            self.assertEqual(mocked.call_count, 2)


if __name__ == "__main__":
    unittest.main()
