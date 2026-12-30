import unittest
import cv2
import numpy as np
from ui.leaf_detail import crop_leaf, render_leaf_views


class LeafDetailTests(unittest.TestCase):
    def setUp(self):
        # 100x120 BGR görsel, ortasında koyu lezyon deliği olan yaprak
        self.image = np.full((120, 100, 3), (30, 160, 40), dtype=np.uint8)
        self.mask = np.zeros((120, 100), dtype=np.uint8)
        cv2.rectangle(self.mask, (20, 20), (80, 90), 255, -1)
        cv2.circle(self.mask, (50, 55), 10, 0, -1)  # lezyon deliği
        self.lesion = np.zeros((120, 100), dtype=np.uint8)
        cv2.circle(self.lesion, (50, 55), 10, 255, -1)
        self.leaf = {"index": 2, "mask": self.mask, "bbox": (20, 20, 61, 71)}

    def test_crop_leaf_pads_and_clamps_to_image(self):
        crop, (x1, y1, x2, y2) = crop_leaf(self.image, (0, 0, 20, 20), pad=8)
        self.assertEqual((x1, y1, x2, y2), (0, 0, 28, 28))
        self.assertEqual(crop.shape[:2], (28, 28))

    def test_isolated_leaf_preserves_lesion_hole(self):
        views = render_leaf_views(self.image, self.leaf, self.lesion)
        self.assertEqual(set(views), {"crop", "overlay", "isolated"})
        # kırpım içindeki lezyon merkezi (50-12=38, 55-12=43)
        self.assertFalse(np.all(views["isolated"][43, 38] == 0))
        self.assertTrue(np.all(views["isolated"][0, 0] == 0))
        # overlay'de lezyon kırmızı kanala sahip (BGR: R yüksek)
        self.assertGreater(int(views["overlay"][43, 38, 2]), int(views["overlay"][43, 38, 0]))

    def test_lesion_mask_fallback_when_visual_empty(self):
        empty = np.zeros((120, 100), dtype=np.uint8)
        views_a = render_leaf_views(self.image, self.leaf, empty, self.lesion)
        views_b = render_leaf_views(self.image, self.leaf, self.lesion)
        self.assertTrue(np.array_equal(views_a["overlay"], views_b["overlay"]))
