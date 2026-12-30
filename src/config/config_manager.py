"""
Argon-bilig — Konfigürasyon ve Bilgi Bankası Yöneticisi
Sorumluluk: settings.yaml dosyasını yükler, tip doğrulaması yapar,
çıkarım hattına sabitleri sağlar ve arayüzden gelen güncellemeleri diske yazar.
"""

from pathlib import Path
from typing import Any, Optional

import yaml


class ConfigManager:
    """settings.yaml dosyasını güvenli yöneten sınıf (ilk erişimde yüklenir)."""

    _instance: Optional["ConfigManager"] = None

    def __new__(cls, *args, **kwargs):
        # Uygulama genelinde tek bir konfigürasyon nesnesi kullanılır
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self, config_path: str | Path | None = None):
        if self._initialized:
            return

        # Ayar dosyasına göre dinamik yol belirleme
        if config_path:
            self.config_path = Path(config_path)
        else:
            base_dir = Path(__file__).resolve().parent.parent
            self.config_path = base_dir / "config" / "settings.yaml"

        self.config: dict[str, Any] = {}
        self.reload()
        self._initialized = True

    def reload(self) -> None:
        """YAML dosyasını diskten yeniden okur."""
        if not self.config_path.exists():
            raise FileNotFoundError(
                f"Konfigürasyon dosyası bulunamadı: {self.config_path.resolve()}"
            )

        with open(self.config_path, "r", encoding="utf-8") as f:
            self.config = yaml.safe_load(f) or {}

    def save(self) -> None:
        """Mevcut bellekteki ayarları settings.yaml dosyasına kaydeder."""
        with open(self.config_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(
                self.config,
                f,
                default_flow_style=False,
                allow_unicode=True,
                sort_keys=False,
            )

    def models_dir(self) -> Path:
        """ONNX modellerinin tek kaynağı; uygulama köküne (src/) göre CWD'den bağımsız çözülür."""
        app_root = self.config_path.resolve().parent.parent
        return (app_root / self.huggingface_config["local_dir"]).resolve()

    # --- Özellik Bayrakları ---
    @property
    def features(self) -> dict[str, bool]:
        return self.config.get("features", {})

    def feature_enabled(self, name: str) -> bool:
        """Bayrak tanımlı değilse özellik kapalı sayılır."""
        return bool(self.features.get(name, False))

    # --- Hugging Face & Model Deposu ---
    @property
    def huggingface_config(self) -> dict[str, Any]:
        return self.config.get("huggingface", {})

    # --- Donanım Sağlayıcıları (GPU/CPU Fallback) ---
    @property
    def execution_providers(self) -> list[str]:
        hw = self.config.get("hardware", {})
        return hw.get("providers", ["CUDAExecutionProvider", "CPUExecutionProvider"])

    # --- Model Çıkarım Parametreleri ---
    @property
    def pipeline_config(self) -> dict[str, Any]:
        return self.config.get("model_pipeline", {})

    @property
    def thresholds(self) -> dict[str, float]:
        return self.pipeline_config.get("thresholds", {})

    # --- Teşhis Sınıfları ---
    @property
    def classes(self) -> dict[str, str]:
        return self.config.get("classes", {})

    # --- Kültürel Önlemler ve Yönlendirme ---
    @property
    def guidance(self) -> dict[str, Any]:
        """Rehber sözlüğü; ortak disclaimer her sınıf rehberine yansıtılır."""
        raw = self.config.get("guidance", {})
        common_disclaimer = raw.get("disclaimer", "")
        result = dict(raw)
        for key, value in raw.items():
            if isinstance(value, dict):
                entry = dict(value)
                entry.setdefault("disclaimer", common_disclaimer)
                result[key] = entry
        return result

    def guidance_for(self, disease: str) -> dict[str, Any]:
        """Bir sınıfın rehberini ortak disclaimer ile birlikte döndürür."""
        entry = dict(self.guidance.get(disease, {}))
        entry["disclaimer"] = self.guidance.get("disclaimer", "")
        return entry

    def update_guidance(
        self,
        disease_key: str,
        title: str,
        cultural: str,
        redirect: str,
        disclaimer: str | None = None,
    ) -> None:
        """Bir sınıfın kültürel önlem metinlerini günceller; uyarı ortaktır."""
        guidance = self.config.setdefault("guidance", {})
        disease_entry = guidance.setdefault(disease_key, {})
        disease_entry.update(
            {
                "title": title,
                "cultural": cultural,
                "redirect": redirect,
            }
        )
        disease_entry.pop("disclaimer", None)
        if disclaimer is not None:
            guidance["disclaimer"] = disclaimer
        self.save()

    # --- Çeşit & İklim Eşikleri ---
    @property
    def active_cultivar(self) -> dict[str, Any]:
        cultivars = self.config.get("cultivars", {})
        active_key = cultivars.get("active", "gemlik")
        presets = cultivars.get("presets", {})
        return presets.get(active_key, presets.get("gemlik", {}))

    def set_active_cultivar(self, preset_key: str) -> None:
        """Aktif zeytin çeşidini değiştirir (Gemlik, Ayvalık vb.)."""
        if "cultivars" in self.config:
            self.config["cultivars"]["active"] = preset_key
            self.save()


def get_config() -> ConfigManager:
    """Yapılandırmayı ilk çağrıda yükler, sonraki çağrılarda önbellekten döndürür."""
    return ConfigManager()
