import unittest

import numpy as np

from core.model_eval import (
    box_iou_matrix,
    classification_metrics,
    compute_ap,
    confusion_matrix,
    curve_metrics,
    mask_iou_matrix,
    match_predictions,
)


class TestModelEval(unittest.TestCase):
    def test_confusion_matrix(self):
        cm = confusion_matrix([0, 1, 1, 2], [0, 2, 1, 2], 3)
        expected = np.array([[1, 0, 0], [0, 1, 1], [0, 0, 1]])
        self.assertTrue(np.array_equal(cm, expected))

    def test_classification_metrics(self):
        m = classification_metrics([0, 1, 1, 2], [0, 2, 1, 2], 3)
        self.assertAlmostEqual(m["accuracy"], 0.75)
        self.assertEqual([c["support"] for c in m["per_class"]], [1, 2, 1])
        c1 = m["per_class"][1]
        self.assertAlmostEqual(c1["precision"], 1.0)
        self.assertAlmostEqual(c1["recall"], 0.5)
        self.assertAlmostEqual(c1["f1"], 0.6667, places=3)
        self.assertAlmostEqual(m["macro_f1"], 0.7778, places=3)
        self.assertAlmostEqual(m["weighted_precision"], 0.875, places=3)

    def test_box_and_mask_iou(self):
        a = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], dtype=float)
        b = np.array([[0, 0, 10, 10], [100, 100, 110, 110]], dtype=float)
        iou = box_iou_matrix(a, b)
        self.assertAlmostEqual(iou[0, 0], 1.0)
        self.assertAlmostEqual(iou[0, 1], 0.0)
        self.assertAlmostEqual(iou[1, 0], 0.0)
        mask = np.zeros((10, 10), dtype=np.uint8)
        mask[2:6, 2:6] = 1
        mi = mask_iou_matrix([mask, mask], [mask])
        self.assertAlmostEqual(mi[0, 0], 1.0)
        self.assertEqual(mask_iou_matrix([], [mask]).shape, (0, 1))

    def test_match_predictions_greedy(self):
        scores = np.array([0.9, 0.8, 0.7])
        iou = np.array([[0.9, 0.1], [0.4, 0.8], [0.95, 0.0]])
        self.assertTrue(np.array_equal(match_predictions(scores, iou, 0.5), [True, True, False]))
        self.assertTrue(np.array_equal(match_predictions(scores, iou, 0.85), [True, False, False]))

    def test_compute_ap(self):
        self.assertAlmostEqual(compute_ap([True, True], [0.9, 0.8], 2), 1.0)
        self.assertAlmostEqual(compute_ap([False], [0.9], 1), 0.0)
        self.assertEqual(compute_ap([], [], 0), 0.0)

    def test_curve_metrics(self):
        p, r, f1 = curve_metrics(
            np.array([0.9, 0.5, 0.2]),
            np.array([True, False, True]),
            2,
            np.array([0.8, 0.4, 0.1]),
        )
        np.testing.assert_allclose(p, [1.0, 0.5, 2 / 3], rtol=1e-6)
        np.testing.assert_allclose(r, [0.5, 0.5, 1.0], rtol=1e-6)
        np.testing.assert_allclose(f1, [2 / 3, 0.5, 0.8], rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
