import tempfile
import unittest
from pathlib import Path

import numpy as np

import isolate_leaves as il


class IsolateLeavesTest(unittest.TestCase):
    def test_combine_masks_empty(self):
        self.assertIsNone(il.combine_masks(None, None))

    def test_combine_masks_union(self):
        leaf = np.array([[255, 0], [0, 0]], dtype=np.uint8)
        lesion = np.array([[0, 0], [0, 255]], dtype=np.uint8)
        expected = np.array([[255, 0], [0, 255]], dtype=np.uint8)
        np.testing.assert_array_equal(il.combine_masks(leaf, lesion), expected)

    def test_crop_for_leaf_includes_lesion(self):
        image = np.zeros((10, 10, 3), dtype=np.uint8)
        leaf = np.zeros((10, 10), dtype=np.uint8)
        leaf[2:4, 2:4] = 255
        lesion = np.zeros((10, 10), dtype=np.uint8)
        lesion[7:9, 7:9] = 255

        crop, mask = il.crop_for_leaf(image, leaf, lesion)
        self.assertEqual(crop.shape[:2], (7, 7))
        self.assertTrue(np.all(mask[0:2, 0:2] == 255))
        self.assertTrue(np.all(mask[5:7, 5:7] == 255))

    def test_crop_for_leaf_no_mask(self):
        image = np.zeros((10, 10, 3), dtype=np.uint8)
        empty = np.zeros((10, 10), dtype=np.uint8)
        self.assertEqual(il.crop_for_leaf(image, empty, None), (None, None))

    def test_leaf_filename(self):
        self.assertEqual(il.leaf_filename("mite_0001_d1.jpg", 2, 3), "mite_0001_d1_leaf2.jpg")
        self.assertEqual(il.leaf_filename("mite_0001_d1.jpg", 1, 1), "mite_0001_d1.jpg")

    def test_should_process_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image_dir = root / "images"
            out_dir = root / "out"
            image_dir.mkdir()
            out_dir.mkdir()
            name = "healthy_0001_d1.jpg"
            (image_dir / name).write_bytes(b"x")
            (out_dir / name).write_bytes(b"y")

            self.assertFalse(il.should_process(name, image_dir, out_dir, True))
            self.assertTrue(il.should_process(name, image_dir, out_dir, False))
            self.assertFalse(
                il.should_process("yok.jpg", image_dir, out_dir, False)
            )

    def test_manifest_rows(self):
        manifest = (
            Path(__file__).parent.parent
            / "data/datasets/selected/classification/classification_manifest.csv"
        )
        rows = il.load_manifest_rows(manifest)
        self.assertEqual(len(rows), 4692)
        self.assertEqual(
            {r["class"] for r in rows}, {"healthy", "mite", "peacock"}
        )


if __name__ == "__main__":
    unittest.main()
