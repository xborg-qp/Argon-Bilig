"""Argon-bilig — Tarihsel İklim Arşivi ve Biyolojik İnkübasyon Servisi

Sorumluluk: 60 günlük inkübasyon zaman şeridi (-30 gün geçmiş / +16 gün
gelecek), ERA5 reanaliz uydusu ile son 365 günün kış soğuklama saati (<7.2°C) ve
yıllık yağış analizi.
"""

from __future__ import annotations

import logging
import time
from datetime import UTC, date, datetime, timedelta
from typing import Any

import requests

from config.config_manager import ConfigManager, get_config

logger = logging.getLogger(__name__)


class HistoricalArchiveServiceEngine:
    """ERA5 iklim arşivi ve kuluçka zaman şeridi analiz motoru."""

    def __init__(self, cfg: ConfigManager | None = None, cache_ttl_sec: int = 1800):
        self.cfg = cfg or get_config()
        self.cache_ttl_sec = cache_ttl_sec
        self._timeline_cache: dict[str, dict[str, Any]] = {}
        self._annual_cache: dict[str, dict[str, Any]] = {}

    def _get_cache_key(self, lat: float, lon: float) -> str:
        return f"{lat:.3f}_{lon:.3f}"

    def calculate_daily_chilling_hours(self, t_min: float) -> int:
        """Kış soğuklama saati hesabı: 0°C < Tmin <= 7.2°C ise 7 saat."""
        if 0.0 < t_min <= 7.2:
            return 7
        return 0

    def evaluate_daily_peacock_risk(
        self, t_mean: float, hum: float, rain: float
    ) -> tuple[int, str, bool]:
        """Günlük ortalama verilerden Halkalı Leke çimlenme risk skoru çıkarır."""
        cultivar = self.cfg.active_cultivar
        th = cultivar.get("thresholds", {})
        temp_min = th.get("peacock_temp_min", 10.0)
        temp_max = th.get("peacock_temp_max", 20.0)
        hum_th = th.get("peacock_humidity_min", 85.0)
        rain_trigger = th.get("peacock_rain_trigger", 2.0)

        is_optimum_temp = temp_min <= t_mean <= temp_max
        score = 12

        if is_optimum_temp:
            if hum >= hum_th:
                if rain >= rain_trigger:
                    score = min(100, int(85 + min(13.0, rain * 2.0)))
                else:
                    score = 68
            elif hum >= 75.0:
                score = 45

        level = "low"
        if score >= 80:
            level = "critical"
        elif score >= 65:
            level = "high"
        elif score >= 45:
            level = "moderate"

        return score, level, score >= 65

    def get_incubation_timeline(
        self,
        lat: float | None = None,
        lon: float | None = None,
        force_refresh: bool = False,
    ) -> dict[str, Any]:
        """Geçmiş 30 gün ve gelecek 16 günlük inkübasyon zaman çizelgesini modeller."""
        loc_cfg = self.cfg.config.get("location", {})
        t_lat = (
            round(float(lat), 4)
            if lat is not None
            else float(loc_cfg.get("latitude", 40.4286))
        )
        t_lon = (
            round(float(lon), 4)
            if lon is not None
            else float(loc_cfg.get("longitude", 29.1556))
        )

        cache_key = self._get_cache_key(t_lat, t_lon)
        now = time.time()

        if (
            not force_refresh
            and cache_key in self._timeline_cache
            and (now - self._timeline_cache[cache_key]["time"]) < self.cache_ttl_sec
        ):
            return self._timeline_cache[cache_key]["data"]

        try:
            url = "https://api.open-meteo.com/v1/forecast"
            params = {
                "latitude": t_lat,
                "longitude": t_lon,
                "past_days": 30,
                "forecast_days": 16,
                "daily": "temperature_2m_max,temperature_2m_min,temperature_2m_mean,precipitation_sum,relative_humidity_2m_mean",
                "timezone": "auto",
            }
            res = requests.get(url, params=params, timeout=10)
            res.raise_for_status()
            data = res.json()

            daily = data.get("daily", {})
            dates = daily.get("time", [])
            t_max_list = daily.get("temperature_2m_max", [])
            t_min_list = daily.get("temperature_2m_min", [])
            t_mean_list = daily.get("temperature_2m_mean", [])
            rain_list = daily.get("precipitation_sum", [])
            hum_list = daily.get("relative_humidity_2m_mean", [])

            today_str = date.today().isoformat()

            past_rain_sum = 0.0
            past_risk_days = 0
            future_rain_sum = 0.0
            daily_points = []

            for idx, d_str in enumerate(dates):
                is_past = d_str < today_str
                is_today = d_str == today_str

                t_max = float(t_max_list[idx] or 0.0)
                t_min = float(t_min_list[idx] or 0.0)
                t_mean = float(t_mean_list[idx] or (t_max + t_min) / 2.0)
                rain = max(0.0, float(rain_list[idx] or 0.0))
                hum = max(0.0, min(100.0, float(hum_list[idx] or 0.0)))

                score, level, is_risk = self.evaluate_daily_peacock_risk(
                    t_mean, hum, rain
                )

                if is_past:
                    past_rain_sum += rain
                    if is_risk:
                        past_risk_days += 1
                else:
                    future_rain_sum += rain

                daily_points.append(
                    {
                        "date": d_str,
                        "is_past": is_past,
                        "is_today": is_today,
                        "t_max": round(t_max, 1),
                        "t_min": round(t_min, 1),
                        "t_mean": round(t_mean, 1),
                        "rain": round(rain, 1),
                        "humidity": round(hum),
                        "risk_score": score,
                        "risk_level": level,
                    }
                )

            result = {
                "daily_points": daily_points,
                "summary_stats": {
                    "past_rain_sum": round(past_rain_sum, 1),
                    "past_risk_days_count": past_risk_days,
                    "future_rain_sum": round(future_rain_sum, 1),
                    "total_observed_days": len(daily_points),
                },
                "generated_at": datetime.now(UTC).isoformat(),
            }

            self._timeline_cache[cache_key] = {"data": result, "time": now}
            return result

        except Exception as exc:  # noqa: BLE001
            logger.warning("İnkübasyon zaman çizelgesi hatası: %s", exc)
            return {
                "daily_points": [],
                "summary_stats": {
                    "past_rain_sum": 0.0,
                    "past_risk_days_count": 0,
                    "future_rain_sum": 0.0,
                    "total_observed_days": 0,
                },
                "generated_at": datetime.now(UTC).isoformat(),
            }

    def get_annual_climate_archive(
        self,
        lat: float | None = None,
        lon: float | None = None,
        force_refresh: bool = False,
    ) -> dict[str, Any]:
        """ERA5 Reanalysis üzerinden son 365 günün iklim geçmişini hesaplar."""
        loc_cfg = self.cfg.config.get("location", {})
        t_lat = (
            round(float(lat), 4)
            if lat is not None
            else float(loc_cfg.get("latitude", 40.4286))
        )
        t_lon = (
            round(float(lon), 4)
            if lon is not None
            else float(loc_cfg.get("longitude", 29.1556))
        )

        cache_key = self._get_cache_key(t_lat, t_lon)
        now = time.time()

        if (
            not force_refresh
            and cache_key in self._annual_cache
            and (now - self._annual_cache[cache_key]["time"]) < self.cache_ttl_sec
        ):
            return self._annual_cache[cache_key]["data"]

        try:
            end_date = date.today() - timedelta(days=5)
            start_date = end_date - timedelta(days=365)

            url = "https://archive-api.open-meteo.com/v1/archive"
            params = {
                "latitude": t_lat,
                "longitude": t_lon,
                "start_date": start_date.isoformat(),
                "end_date": end_date.isoformat(),
                "daily": "temperature_2m_max,temperature_2m_min,temperature_2m_mean,precipitation_sum,relative_humidity_2m_mean",
                "timezone": "auto",
            }
            res = requests.get(url, params=params, timeout=12)
            res.raise_for_status()
            data = res.json()

            daily = data.get("daily", {})
            dates = daily.get("time", [])
            t_mins = daily.get("temperature_2m_min", [])
            t_means = daily.get("temperature_2m_mean", [])
            rains = daily.get("precipitation_sum", [])
            hums = daily.get("relative_humidity_2m_mean", [])

            total_rain = 0.0
            chilling_hours = 0
            high_risk_days = 0
            month_buckets: dict[str, dict[str, Any]] = {}

            for idx, d_str in enumerate(dates):
                month_key = d_str[:7]
                t_min = float(t_mins[idx]) if t_mins[idx] is not None else 10.0
                t_mean = float(t_means[idx]) if t_means[idx] is not None else 15.0
                rain = max(0.0, float(rains[idx])) if rains[idx] is not None else 0.0
                hum = (
                    max(0.0, min(100.0, float(hums[idx])))
                    if hums[idx] is not None
                    else 65.0
                )

                total_rain += rain
                chilling_hours += self.calculate_daily_chilling_hours(t_min)

                _, _, is_risk = self.evaluate_daily_peacock_risk(t_mean, hum, rain)
                if is_risk:
                    high_risk_days += 1

                if month_key not in month_buckets:
                    month_buckets[month_key] = {
                        "month": month_key,
                        "temp_sum": 0.0,
                        "count": 0,
                        "rain_sum": 0.0,
                        "risk_days": 0,
                    }

                bucket = month_buckets[month_key]
                bucket["temp_sum"] += t_mean
                bucket["count"] += 1
                bucket["rain_sum"] += rain
                if is_risk:
                    bucket["risk_days"] += 1

            monthly_summaries = []
            for month_key in sorted(month_buckets.keys()):
                bucket = month_buckets[month_key]
                avg_t = bucket["temp_sum"] / bucket["count"] if bucket["count"] > 0 else 0.0
                monthly_summaries.append(
                    {
                        "month": bucket["month"],
                        "avg_temp": round(avg_t, 1),
                        "total_rain": round(bucket["rain_sum"], 1),
                        "risk_days": bucket["risk_days"],
                    }
                )

            result = {
                "total_rainfall_mm": round(total_rain, 1),
                "chilling_hours_estimate": chilling_hours,
                "high_risk_days_count": high_risk_days,
                "monthly_summaries": monthly_summaries,
                "generated_at": datetime.now(UTC).isoformat(),
            }

            self._annual_cache[cache_key] = {"data": result, "time": now}
            return result

        except Exception as exc:  # noqa: BLE001
            logger.warning("ERA5 arşiv analizi hatası: %s", exc)
            return {
                "total_rainfall_mm": None,
                "chilling_hours_estimate": None,
                "high_risk_days_count": None,
                "monthly_summaries": [],
                "generated_at": datetime.now(UTC).isoformat(),
                "fallback_triggered": True,
                "failure_reason": str(exc),
            }


_historical_archive_service: HistoricalArchiveServiceEngine | None = None


def get_historical_archive_service(
    cfg: ConfigManager | None = None,
) -> HistoricalArchiveServiceEngine:
    """Arşiv servis örneğini ilk çağrıda oluşturur ve önbellekten döndürür."""
    global _historical_archive_service
    if cfg is not None:
        if (
            _historical_archive_service is None
            or _historical_archive_service.cfg is not cfg
        ):
            _historical_archive_service = HistoricalArchiveServiceEngine(cfg)
        return _historical_archive_service
    if _historical_archive_service is None:
        _historical_archive_service = HistoricalArchiveServiceEngine(get_config())
    return _historical_archive_service
