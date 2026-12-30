import tempfile
import unittest
from pathlib import Path

import train_classification as tc


class TrainClassificationTest(unittest.TestCase):
    def test_class_order(self):
        self.assertEqual(
            tc.CLASS_TO_INDEX, {"healthy": 0, "mite": 1, "peacock": 2}
        )

    def test_default_data_dir(self):
        self.assertEqual(tc.DEFAULT_DATA_DIR.name, "classification")

    def test_manifest_rows(self):
        manifest = (
            Path(__file__).parent.parent
            / "data/datasets/selected/classification/classification_manifest.csv"
        )
        rows = tc.load_rows(manifest)
        self.assertEqual(len(rows), 4692)
        self.assertEqual(
            {r["class"] for r in rows}, {"healthy", "mite", "peacock"}
        )
        self.assertEqual(
            {r["split"] for r in rows}, {"train", "val", "test"}
        )

    def test_resolve_image_name_prefers_isolated(self):
        row = {
            "new_filename": "mite_0001_d1.jpg",
            "isolated_filename": "mite_0001_d1_leaf2.jpg",
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / row["new_filename"]).write_bytes(b"x")
            (root / row["isolated_filename"]).write_bytes(b"y")
            self.assertEqual(
                tc.resolve_image_name(row, root), "mite_0001_d1_leaf2.jpg"
            )

    def test_resolve_image_name_fallback(self):
        row = {"new_filename": "mite_0001_d1.jpg"}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / row["new_filename"]).write_bytes(b"x")
            self.assertEqual(
                tc.resolve_image_name(row, root), "mite_0001_d1.jpg"
            )


if __name__ == "__main__":
    unittest.main()
