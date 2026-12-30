"""Gerçek ONNX modelleriyle uçtan uca çıkarım duman testi.

Sınıf sırası (models/onnx/README.md):
- Segmentasyon: 0=leaf, 1=lesion
- Sınıflandırma: 0=healthy, 1=mite, 2=peacock
"""

import unittest
from pathlib import Path

import cv2
import numpy as np

from config.config_manager import get_config
from core.cv_engine import preprocess_for_classifier
from core.model_downloader import model_files_exist
from core.pipeline import OliveDiagnosisPipeline

ROOT = Path(__file__).resolve().parents[2]
SAMPLE = ROOT / "training/data/classification/mite_0001_d1.jpg"
_CFG = get_config()
_MODEL_NAMES = (
    _CFG.huggingface_config.get("yolo_filename", "yolov8_zeytin_seg.onnx"),
    _CFG.huggingface_config.get("classifier_filename", "efficientnet_classifier.onnx"),
)
_MODELS_READY = model_files_exist(_CFG.models_dir(), _MODEL_NAMES)

CLASS_ORDER = ("healthy", "mite", "peacock")
MITE_INDEX = CLASS_ORDER.index("mite")
CONTRACT_KEYS = {
    "disease",
    "type",
    "confidence",
    "guidance",
    "probabilities",
    "severity",
    "leaf_confidence",
    "lesion_confidence",
    "leaf_polygon",
    "lesion_polygon",
    "isolated_leaf",
    "leaf_mask",
    "lesion_mask",
    "lesion_visual_mask",
    "primary_index",
    "leaves",
    "leaf_results",
    "detected_leaf_count",
}


@unittest.skipUnless(
    SAMPLE.exists() and _MODELS_READY,
    "ONNX smoke test requires local sample image and model files",
)
class ONNXSmokeTests(unittest.TestCase):
    def test_new_onnx_diagnosis(self):
        img = cv2.imread(str(SAMPLE))
        self.assertIsNotNone(img)

        pipeline = OliveDiagnosisPipeline()
        result = pipeline.diagnose(img)

        self.assertEqual(set(result.keys()), CONTRACT_KEYS)
        self.assertGreaterEqual(result["detected_leaf_count"], 1)
        self.assertGreaterEqual(len(result["leaves"]), 1)
        self.assertGreaterEqual(len(result["leaf_results"]), 1)
        self.assertTrue(np.any(result["leaf_mask"] == 255))
        self.assertTrue(np.any(result["lesion_mask"] == 255))

        cfg = get_config()
        for leaf_result in result["leaf_results"]:
            probs = leaf_result["probabilities"]
            self.assertEqual(set(probs.keys()), set(CLASS_ORDER))
            predicted_index = max(range(len(CLASS_ORDER)), key=lambda i: probs[CLASS_ORDER[i]])
            self.assertEqual(predicted_index, MITE_INDEX)
            self.assertEqual(leaf_result["type"], "mite")
            self.assertEqual(leaf_result["disease"], cfg.classes["mite"])
            self.assertTrue(leaf_result["has_lesion"])

        self.assertEqual(result["type"], "mite")
        self.assertEqual(result["disease"], cfg.classes["mite"])
        self.assertEqual(result["probabilities"]["mite"], max(result["probabilities"].values()))

        # Ham sınıflandırıcı logits çıktısında 1. indeks (mite) baskın olmalı
        tensor = preprocess_for_classifier(result["isolated_leaf"], target_size=224)
        input_name = pipeline.classifier_session.get_inputs()[0].name
        logits = pipeline.classifier_session.run(None, {input_name: tensor})[0][0]
        self.assertEqual(len(logits), len(CLASS_ORDER))
        self.assertEqual(int(np.argmax(logits)), MITE_INDEX)


if __name__ == "__main__":
    unittest.main()
