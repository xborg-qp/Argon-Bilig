import unittest

from config.config_manager import get_config
from services.risk_service import get_risk_service


class TestRiskServiceGuidance(unittest.TestCase):
    def setUp(self):
        self.cfg = get_config()
        self.risk_service = get_risk_service()
        self._old = dict(self.cfg.config)
        self.cfg.config["guidance"] = {
            "peacock": {"cultural": "Taç havalanması", "redirect": "Uzmana danışın"},
            "mite": {"cultural": "Sürgün takibi", "redirect": "Uzmana danışın"},
            "healthy": {"cultural": "Bakım", "redirect": "Gözlem"},
        }

    def tearDown(self):
        self.cfg.config.clear()
        self.cfg.config.update(self._old)

    def test_critical_peacock_action_has_no_chemical(self):
        out = self.risk_service.evaluate_dual_risk(
            weather_data={
                "current": {"temperature": 16, "humidity": 92},
                "forecast48h": {"total_rain_mm": 6.0},
            }
        )
        action = out["peacock"]["action"].lower()
        for word in ["bordo", "bakır", "kükürt", "abamectin", "ilaç"]:
            self.assertNotIn(word, action)


if __name__ == "__main__":
    unittest.main()
