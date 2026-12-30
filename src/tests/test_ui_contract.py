import unittest
from pathlib import Path

UI = Path(__file__).resolve().parents[1] / "ui"
APP = UI.parent / "app.py"


class UIContractTests(unittest.TestCase):
    def test_single_level_sidebar_navigation(self):
        src = APP.read_text(encoding="utf-8")
        self.assertNotIn("st.tabs(", src)
        for label in ("Teşhis", "Rehber", "Ayarlar", "Arayüz sürümü"):
            self.assertIn(label, src)

    def test_no_dev_or_test_ui(self):
        self.assertFalse((UI / "tab_testing.py").exists())
        src = (UI / "tab_diagnosis.py").read_text(encoding="utf-8")
        for bad in ("Zemin izolasyonu", "Hassas lezyon gösterimi", "hardware_status", "st.error"):
            self.assertNotIn(bad, src)

    def test_esp32_hidden_when_flag_off(self):
        src = (UI / "styles.py").read_text(encoding="utf-8")
        self.assertNotIn("ESP32 Bağlantısı Yok", src)

    def test_system_status_in_settings(self):
        src = (UI / "tab_settings.py").read_text(encoding="utf-8")
        self.assertIn("Sistem durumu", src)

    def test_no_sha_verification(self):
        for p in [APP, *UI.glob("*.py")]:
            self.assertNotIn("sha256", p.read_text(encoding="utf-8").lower())

    def test_tab_map_gates_esp32_service_and_card(self):
        lines = (UI / "tab_map.py").read_text(encoding="utf-8").splitlines()
        gates = [
            i for i, line in enumerate(lines)
            if 'if cfg.feature_enabled("enable_esp32"):' in line
        ]
        self.assertTrue(gates)
        for needle in (
            "get_esp32_service(cfg).get_telemetry(",
            '_metric_card("Saha istasyonu"',
        ):
            uses = [i for i, line in enumerate(lines) if needle in line]
            self.assertTrue(uses, needle)
            for i in uses:
                indent = len(lines[i]) - len(lines[i].lstrip())
                self.assertTrue(
                    any(
                        g < i
                        and indent > (len(lines[g]) - len(lines[g].lstrip()))
                        for g in gates
                    ),
                    f"{needle} must be gated on enable_esp32",
                )

    def test_app_caches_telemetry_and_passes_esp_online_to_header(self):
        src = APP.read_text(encoding="utf-8")
        self.assertIn("@st.cache_data(ttl=", src)
        self.assertIn("render_brand_header(is_esp_online=esp_online)", src)

    def test_safe_text_escapes_html(self):
        from ui.styles import safe_text

        raw = "<b>x</b> <script>alert('x')</script> \"q\" 's'"
        escaped = safe_text(raw)
        self.assertNotIn("<b>", escaped)
        self.assertNotIn("<script>", escaped)
        self.assertIn("&lt;b&gt;x&lt;/b&gt;", escaped)
        self.assertIn("&lt;script&gt;alert(&#x27;x&#x27;)&lt;/script&gt;", escaped)
        self.assertIn("&quot;q&quot;", escaped)

    def test_dynamic_html_uses_safe_text(self):
        for p in [
            APP,
            UI / "tab_diagnosis.py",
            UI / "tab_settings.py",
            UI / "tab_diagnosis_v2.py",
            UI / "diagnosis_v2_helpers.py",
        ]:
            src = p.read_text(encoding="utf-8")
            self.assertIn("safe_text(", src, p.name)
        diagnosis = (UI / "tab_diagnosis.py").read_text(encoding="utf-8")
        self.assertIn("or \"Bu uygulama teşhis amaçlıdır; ilaç veya doz önerisi vermez.\"", diagnosis)

    def test_settings_cultivar_form_persists_chilling_hours(self):
        src = (UI / "tab_settings.py").read_text(encoding="utf-8")
        self.assertIn("Yıllık Kış Soğuklama Hedefi (<7.2°C saat)", src)
        self.assertIn('target["chilling_hours"] = int(chilling_hours)', src)

    def test_diagnosis_ui_leaf_selector_and_three_views(self):
        src = (UI / "tab_diagnosis.py").read_text(encoding="utf-8")
        self.assertIn("render_leaf_views", src)
        self.assertIn('st.radio(', src)
        self.assertIn("Yaprak ", src)
        # 1 yüklenen + 1 tam teşhis + 3 yaprak detayı = 5
        self.assertEqual(src.count("st.image("), 5)
        for field in ("severity", "probabilities", "isolated", "overlay", "crop"):
            self.assertIn(field, src)

    def test_single_leaf_hides_selector(self):
        src = (UI / "tab_diagnosis.py").read_text(encoding="utf-8")
        self.assertIn("len(leaf_results) > 1", src)

    def test_selected_index_resets_or_clamps_on_new_upload(self):
        src = (UI / "tab_diagnosis.py").read_text(encoding="utf-8")
        self.assertIn("st.session_state", src)
        self.assertIn("file_id", src)

    def test_detail_html_escaped_and_no_tabs(self):
        src = (UI / "tab_diagnosis.py").read_text(encoding="utf-8")
        self.assertNotIn("st.tabs(", src)
        self.assertGreaterEqual(src.count("safe_text("), 3)


if __name__ == "__main__":
    unittest.main()
