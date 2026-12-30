import tempfile
import unittest
from pathlib import Path

import yaml

from config.config_manager import ConfigManager, get_config


class TestFeatureFlags(unittest.TestCase):
    def setUp(self):
        ConfigManager._instance = None
        self.tmp = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False)
        self.tmp_path = Path(self.tmp.name)
        try:
            yaml.safe_dump({"features": {"enable_map": False}}, self.tmp)
            self.tmp.close()
            self.cfg = ConfigManager(self.tmp_path)
        except Exception:
            self.tmp.close()
            self.tmp_path.unlink(missing_ok=True)
            ConfigManager._instance = None
            raise

    def tearDown(self):
        try:
            self.tmp_path.unlink(missing_ok=True)
        finally:
            ConfigManager._instance = None

    def test_feature_enabled_reads_false(self):
        self.assertFalse(self.cfg.feature_enabled("enable_map"))

    def test_missing_feature_is_false(self):
        self.assertFalse(self.cfg.feature_enabled("enable_esp32"))


class TestConfigManagerAPI(unittest.TestCase):
    def tearDown(self):
        ConfigManager._instance = None

    def test_get_config_is_lazy_cached_singleton(self):
        cfg = get_config()
        self.assertIsInstance(cfg, ConfigManager)
        self.assertIs(get_config(), cfg)
        self.assertEqual(cfg.config_path.name, "settings.yaml")

    def test_guidance_for_includes_common_disclaimer(self):
        cfg = get_config()
        for disease in ("healthy", "peacock", "mite"):
            entry = cfg.guidance_for(disease)
            self.assertEqual(
                entry["disclaimer"],
                "Bu uygulama teşhis amaçlıdır; ilaç veya doz önerisi vermez.",
            )
            self.assertTrue(entry["title"])
            self.assertTrue(entry["cultural"])
            self.assertTrue(entry["redirect"])
        self.assertNotIn("disclaimer", cfg.config["guidance"]["mite"])


if __name__ == "__main__":
    unittest.main()
