"""v2 teşhis ekranı ve v1/v2 seçici için AppTest testleri."""

import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from streamlit.testing.v1 import AppTest

from config.config_manager import get_config
from ui.diagnosis_v2_helpers import default_visual_mode

APP = str(Path(__file__).resolve().parents[1] / "app.py")
UI = Path(__file__).resolve().parents[1] / "ui"


def _fake_image_bytes():
    img = np.full((120, 160, 3), (240, 240, 240), dtype=np.uint8)
    for x in (10, 85):
        cv2.rectangle(img, (x, 20), (x + 60, 100), (60, 140, 70), -1)
    cv2.circle(img, (40, 60), 8, (40, 40, 120), -1)
    ok, buf = cv2.imencode(".png", img)
    assert ok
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
        "disclaimer": "Bu uygulama teşhis amaçlıdır; ilaç veya doz önerisi vermez.",
    }
    leaf_results = []
    for idx, bbox in ((1, (10, 20, 61, 81)), (2, (85, 20, 61, 81))):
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
        for idx, bbox, mask in ((1, (10, 20, 61, 81), mask1), (2, (85, 20, 61, 81), mask2))
    ]
    return {
        "type": "peacock",
        "disease": "Halkalı Leke",
        "confidence": 99.7,
        "guidance": guidance,
        "probabilities": probs,
        "severity": 0.5,
        "leaf_confidence": 90.0,
        "detected_leaf_count": 2,
        "primary_index": 1,
        "leaves": leaves,
        "leaf_results": leaf_results,
        "lesion_mask": lesion,
        "lesion_visual_mask": lesion,
        "isolated_leaf": image.copy(),
    }


def _unknown_diagnose(image, *args, **kwargs):
    return {
        "type": "unknown",
        "disease": "",
        "confidence": 0.0,
        "guidance": {},
        "probabilities": {},
        "severity": 0.0,
        "leaf_confidence": 0.0,
        "detected_leaf_count": 0,
        "primary_index": 0,
        "leaves": [],
        "leaf_results": [],
        "lesion_mask": np.zeros(image.shape[:2], dtype=np.uint8),
        "lesion_visual_mask": np.zeros(image.shape[:2], dtype=np.uint8),
    }


def _button(at, label):
    return [b for b in at.button if b.label == label][0]


def _markdown_text(at):
    return " ".join(m.value for m in at.markdown)


class DiagnosisV2AppTests(unittest.TestCase):
    def _app(self):
        at = AppTest.from_file(APP, default_timeout=120)
        at.run()
        return at

    def _v2(self, at):
        version = [r for r in at.radio if r.label == "Arayüz sürümü"][0]
        version.set_value("v2").run()
        return at

    def _upload(self, at, names):
        at.file_uploader[0].set_value(
            [(name, _fake_image_bytes(), "image/png") for name in names]
        ).run()
        return at

    def test_selector_defaults_v1_and_switches_v2(self):
        with patch("core.pipeline.OliveDiagnosisPipeline.diagnose", side_effect=_fake_diagnose):
            at = self._app()
            version = [r for r in at.radio if r.label == "Arayüz sürümü"][0]
            self.assertEqual(version.value, "v1")
            self.assertIn("Yaprak görselini yükleyin", _markdown_text(at))
            label = "Lezyon gösterimini hassaslaştır (daha fazla kırmızı)"
            self.assertFalse(any(c.label == label for c in at.checkbox))

            self._v2(at)
            self.assertTrue(any(c.label == label for c in at.checkbox))
            self.assertTrue(any(b.label == "Analiz et" for b in at.button))
            self.assertTrue(any(b.label == "Temizle" for b in at.button))

            version = [r for r in at.radio if r.label == "Arayüz sürümü"][0]
            version.set_value("v1").run()
            self.assertFalse(any(c.label == label for c in at.checkbox))
            self.assertIn("Yaprak görselini yükleyin", _markdown_text(at))
            self.assertFalse(at.exception)

    def test_multi_photo_analysis_rows_bars_and_view_cache(self):
        with patch("core.pipeline.OliveDiagnosisPipeline.diagnose", side_effect=_fake_diagnose) as mocked:
            at = self._v2(self._app())
            self._upload(at, ["a.png", "b.png"])
            _button(at, "Analiz et").click().run()
            self.assertEqual(mocked.call_count, 2)
            self.assertEqual(len(at.image), 2)
            md = _markdown_text(at)
            for text in ("Sağlıklı", "Halkalı Leke", "Lezyon oranı: %0.5", "Yaprak 1", "Yaprak 2"):
                self.assertIn(text, md)
            view_radio = [r for r in at.radio if r.label == "Görünüm"][0]
            view_radio.set_value("İzole").run()
            self.assertEqual(mocked.call_count, 2)
            self.assertEqual(len(at.image), 2)
            self.assertFalse(at.exception)

    def test_more_than_five_photos_warns_and_blocks(self):
        with patch("core.pipeline.OliveDiagnosisPipeline.diagnose", side_effect=_fake_diagnose) as mocked:
            at = self._v2(self._app())
            self._upload(at, [f"f{i}.png" for i in range(6)])
            self.assertTrue(any("En fazla 5 fotoğraf" in w.value for w in at.warning))
            self.assertFalse(any(b.label == "Analiz et" for b in at.button))
            self.assertEqual(mocked.call_count, 0)
            self.assertFalse(at.exception)

    def test_sensitivity_toggle_requests_new_mode(self):
        with patch("core.pipeline.OliveDiagnosisPipeline.diagnose", side_effect=_fake_diagnose) as mocked:
            first_mode = default_visual_mode(get_config())
            at = self._v2(self._app())
            self._upload(at, ["a.png"])
            _button(at, "Analiz et").click().run()
            self.assertEqual(mocked.call_count, 1)
            self.assertEqual(mocked.call_args.kwargs["lesion_visual_mode"], first_mode)
            checkbox = [c for c in at.checkbox if c.label.startswith("Lezyon gösterimini hassaslaştır")][0]
            checkbox.set_value(not checkbox.value).run()
            _button(at, "Analiz et").click().run()
            self.assertEqual(mocked.call_count, 2)
            expected = "balanced" if first_mode == "sensitive" else "sensitive"
            self.assertEqual(mocked.call_args.kwargs["lesion_visual_mode"], expected)

    def test_clear_resets_results_and_uploader(self):
        with patch("core.pipeline.OliveDiagnosisPipeline.diagnose", side_effect=_fake_diagnose):
            at = self._v2(self._app())
            self._upload(at, ["a.png"])
            _button(at, "Analiz et").click().run()
            self.assertEqual(len(at.image), 1)
            _button(at, "Temizle").click().run()
            self.assertEqual(at.session_state["v2_results"], {})
            self.assertEqual(len(at.image), 0)
            self.assertFalse(at.file_uploader[0].value)
            self.assertFalse(at.exception)

    def test_corrupt_upload_shows_unreadable_without_inference(self):
        with patch("core.pipeline.OliveDiagnosisPipeline.diagnose", side_effect=_fake_diagnose) as mocked:
            at = self._v2(self._app())
            at.file_uploader[0].set_value(
                [("bozuk.png", b"not-an-image", "image/png")]
            ).run()
            _button(at, "Analiz et").click().run()
            self.assertIn("Görsel okunamadı", _markdown_text(at))
            self.assertFalse(at.exception)
            self.assertEqual(mocked.call_count, 0)

    def test_unknown_leaf_card(self):
        with patch("core.pipeline.OliveDiagnosisPipeline.diagnose", side_effect=_unknown_diagnose):
            at = self._v2(self._app())
            self._upload(at, ["a.png"])
            _button(at, "Analiz et").click().run()
            self.assertIn("Yaprak algılanamadı", _markdown_text(at))
            self.assertFalse(at.exception)

    def test_v2_source_contracts(self):
        src = (UI / "tab_diagnosis_v2.py").read_text(encoding="utf-8")
        self.assertNotIn("st.tabs(", src)
        self.assertIn("safe_text(", src)
        self.assertIn("safe_text(", (UI / "diagnosis_v2_helpers.py").read_text(encoding="utf-8"))
        app_src = (UI.parent / "app.py").read_text(encoding="utf-8")
        self.assertIn("Arayüz sürümü", app_src)
        self.assertIn("v2 — Gelişmiş görünüm", app_src)
        self.assertIn("tab_diagnosis_v2", app_src)


if __name__ == "__main__":
    unittest.main()
