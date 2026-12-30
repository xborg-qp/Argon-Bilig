"""
Argon-bilig — Epidemiyolojik Risk ve Sensör Füzyon Değerlendiricisi
Sorumluluk: Halkalı Leke ve Pas Akarı biyolojik modellerini çalıştırır,
ESP32 telemetrisi ile hava tahminini kaynaştırır ve dinamik risk tamponu üretir.
Çıktılar yalnızca gözlem ve kültürel önlem dili kullanır; ilaç veya doz önermez.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any

from config.config_manager import ConfigManager, get_config

logger = logging.getLogger(__name__)


class DualRiskEvaluatorService:
    """Halkalı Leke ve Pas Akarı için paralel kural motoru."""

    def __init__(self, cfg: ConfigManager | None = None):
        self.cfg = cfg or get_config()

    def evaluate_dual_risk(
        self,
        weather_data: dict[str, Any] | None = None,
        esp_data: dict[str, Any] | None = None,
        lesion_severity: float = 0.0,
    ) -> dict[str, Any]:
        """Meteoroloji ve ESP32 verilerini kaynaştırarak ikili risk değerlendirmesi yapar."""
        cfg = self.cfg
        is_esp_active = bool(
            esp_data
            and esp_data.get("is_online", False)
            and isinstance(esp_data.get("temperature"), (int, float))
            and isinstance(esp_data.get("humidity"), (int, float))
        )

        w_current = weather_data.get("current", {}) if weather_data else {}
        active_temp = float(
            esp_data.get("temperature")
            if is_esp_active
            else w_current.get("temperature", 18.0)
        )
        active_hum = float(
            esp_data.get("humidity")
            if is_esp_active
            else w_current.get("humidity", 65.0)
        )
        is_leaf_wet = bool(esp_data.get("leaf_wetness", False)) if esp_data else False

        w_forecast = weather_data.get("forecast48h", {}) if weather_data else {}
        rain_48h = max(0.0, float(w_forecast.get("total_rain_mm", 0.0)))

        cultivar = cfg.active_cultivar
        th = cultivar.get("thresholds", {})
        guidance_cfg = cfg.guidance

        peacock_eval = self._evaluate_peacock(
            active_temp,
            active_hum,
            rain_48h,
            is_leaf_wet,
            th,
            guidance_cfg.get("peacock", {}),
        )
        mite_eval = self._evaluate_mite(
            active_temp, active_hum, rain_48h, th, guidance_cfg.get("mite", {})
        )

        max_score = max(peacock_eval["score"], mite_eval["score"])
        if lesion_severity > 0.0:
            max_score = min(100, int(max_score + (lesion_severity * 0.5)))

        if max_score >= 80:
            overall_level = "critical"
            overall_color = "#ef4444"
            overall_badge = "Kritik risk"
        elif max_score >= 60:
            overall_level = "high"
            overall_color = "#f97316"
            overall_badge = "Yüksek risk"
        elif max_score >= 40:
            overall_level = "moderate"
            overall_color = "#eab308"
            overall_badge = "Orta düzey risk"
        else:
            overall_level = "low"
            overall_color = "#22c55e"
            overall_badge = "Düşük tehdit"

        dominant_threat = "none"
        overall_title = "Düşük tehdit seviyesi"
        if overall_level != "low":
            dominant_threat = (
                "peacock" if peacock_eval["score"] >= mite_eval["score"] else "mite"
            )
            overall_title = (
                peacock_eval["title"]
                if dominant_threat == "peacock"
                else mite_eval["title"]
            )

        base_radius = cfg.config.get("location", {}).get("default_risk_radius_km", 2.5)
        expansion_factor = 1.0 + (max_score / 100.0) * 1.5 + (lesion_severity / 100.0)
        risk_radius_km = round(base_radius * expansion_factor, 2)

        source_name = (
            "ESP32 saha istasyonu" if is_esp_active else "Open-Meteo tahmin servisi"
        )

        return {
            "peacock": peacock_eval,
            "mite": mite_eval,
            "overall": {
                "score": max_score,
                "level": overall_level,
                "badge": overall_badge,
                "color": overall_color,
                "dominant_threat": dominant_threat,
                "title": overall_title,
                "risk_radius_km": risk_radius_km,
            },
            "metrics": {
                "active_temp": round(active_temp, 1),
                "active_hum": round(active_hum),
                "rain_48h": round(rain_48h, 1),
                "is_esp_active": is_esp_active,
                "leaf_wetness": is_leaf_wet,
                "source": source_name,
                "cultivar": cultivar.get("name", "Gemlik (Trilye)"),
            },
            "evaluated_at": datetime.now().isoformat(),
        }

    def _evaluate_peacock(
        self,
        temp: float,
        hum: float,
        rain_48h: float,
        is_leaf_wet: bool,
        th: dict[str, Any],
        guidance: dict[str, Any],
    ) -> dict[str, Any]:
        """Halkalı Leke (Spilocaea oleagina) spor çimlenme riski."""
        temp_min = th.get("peacock_temp_min", 10.0)
        temp_max = th.get("peacock_temp_max", 20.0)
        hum_th = th.get("peacock_humidity_min", 85.0)
        rain_trigger = th.get("peacock_rain_trigger", 2.0)

        is_temp_opt = temp_min <= temp <= temp_max
        is_moisture_crit = hum >= hum_th or is_leaf_wet
        is_rain_crit = rain_48h >= rain_trigger

        if is_temp_opt and is_moisture_crit:
            if is_rain_crit:
                score = min(100, int(85 + rain_48h * 2))
                level = "critical"
                title = "Kritik enfeksiyon riski (Halkalı Leke)"
                desc = (
                    f"Önümüzdeki 48 saatte yağış ({rain_48h:.1f} mm) ve yüksek nem (%{hum:.0f}) bekleniyor. "
                    "Spor çimlenmesi için koşullar uygun görünüyor."
                )
                action = (
                    "Taç içi havalanmayı artırın, düşen yaprakları toplayın; "
                    "yayılım görürseniz il/ilçe tarım müdürlüğüne danışın."
                )
            else:
                score = 68
                level = "high"
                title = "Yüksek spor tehdidi (Halkalı Leke)"
                desc = (
                    f"Sıcaklık ({temp:.1f}°C) ve nem spor çimlenmesi aralığında. "
                    "Çiğ veya yaprak ıslaklığı riski artırabilir."
                )
                action = (
                    "Sisli/çiğli günlerde yaprak ıslaklığını azaltın, taç içi havalanmayı artırın; "
                    "belirti takibi yapın."
                )
        elif is_temp_opt and hum >= (hum_th - 10.0):
            score = 45
            level = "moderate"
            title = "Orta düzey risk (Halkalı Leke)"
            desc = "Nem seviyesi sınırda. Yağış olmaması durumunda yayılım sınırlı kalabilir."
            action = "Nem birikimini azaltın; rutin yaprak gözlemi yapın."
        else:
            score = 12
            level = "low"
            title = "Düşük tehdit"
            desc = "Mevcut hava koşulları mantari spor çimlenmesi için elverişsiz görünüyor."
            action = "Rutin bahçe kontrollerine devam edin."

        return {
            "score": score,
            "level": level,
            "title": title,
            "description": desc,
            "action": action,
            "redirect": guidance.get("redirect", ""),
        }

    def _evaluate_mite(
        self,
        temp: float,
        hum: float,
        rain_48h: float,
        th: dict[str, Any],
        guidance: dict[str, Any],
    ) -> dict[str, Any]:
        """Zeytin Pas Akarı (Aceria oleae) popülasyon patlama riski."""
        mite_temp_min = th.get("mite_temp_min", 22.0)
        mite_hum_max = th.get("mite_humidity_max", 70.0)
        has_rain_suppression = rain_48h > 5.0

        if temp >= mite_temp_min and hum <= mite_hum_max and not has_rain_suppression:
            excess = temp - mite_temp_min
            score = min(100, int(75 + excess * 3))
            level = "critical" if score >= 80 else "high"
            title = (
                "Kritik pas akarı popülasyonu"
                if level == "critical"
                else "Yüksek zararlı baskısı (Pas Akarı)"
            )
            desc = (
                f"Ilık hava ({temp:.1f}°C) ve kuru mikroklima (%{hum:.0f}) "
                "pas akarı üremesini hızlandırabilir."
            )
            action = (
                "Taze sürgünleri büyüteçle kontrol edin; kolonileşme varsa "
                "il/ilçe tarım müdürlüğüne danışın."
            )
        elif temp >= 19.0 and hum <= 75.0:
            score = 50
            level = "moderate"
            title = "Orta düzey tehdit (Pas Akarı)"
            desc = "Sıcaklıklar yükselme eğiliminde. Yaprak altı sürgün kontrolleri yapılmalıdır."
            action = "Uç sürgünlerde gümüşi renk/paslanma takibi yapın."
        else:
            score = 10
            level = "low"
            title = "Düşük zararlı baskısı"
            desc = "Hava koşulları pas akarlarının çoğalması için elverişsiz görünüyor."
            action = "Rutin sürgün takibi yeterlidir."

        return {
            "score": score,
            "level": level,
            "title": title,
            "description": desc,
            "action": action,
            "redirect": guidance.get("redirect", ""),
        }


_risk_service: DualRiskEvaluatorService | None = None


def get_risk_service(cfg: ConfigManager | None = None) -> DualRiskEvaluatorService:
    """Risk servis örneğini ilk çağrıda oluşturur ve önbellekten döndürür."""
    global _risk_service
    if cfg is not None:
        if _risk_service is None or _risk_service.cfg is not cfg:
            _risk_service = DualRiskEvaluatorService(cfg)
        return _risk_service
    if _risk_service is None:
        _risk_service = DualRiskEvaluatorService(get_config())
    return _risk_service
