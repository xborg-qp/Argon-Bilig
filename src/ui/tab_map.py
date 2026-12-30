"""
CBS Risk Haritası ve İklim Takibi.
Not: Bu modül yalnızca enable_map=true olduğunda app.py tarafından import edilir.
"""

import folium
import streamlit as st
from streamlit_folium import st_folium

from config.config_manager import get_config
from services.historical_archive_service import get_historical_archive_service
from services.risk_service import get_risk_service
from services.weather_service import get_weather_service


def _get_risk_colors(level: str) -> dict[str, str]:
    colors = {
        "critical": {"stroke": "#dc2626", "fill": "#ef4444"},
        "high": {"stroke": "#ea580c", "fill": "#f97316"},
        "moderate": {"stroke": "#d97706", "fill": "#f59e0b"},
        "low": {"stroke": "#059669", "fill": "#10b981"},
    }
    return colors.get(level, colors["low"])


def _offline_telemetry() -> dict:
    """Saha istasyonu kapalıyken risk motoruna verilen nötr çevrimdışı durum."""
    return {
        "is_online": False,
        "temperature": None,
        "humidity": None,
        "leaf_wetness": False,
        "last_seen": None,
        "last_seen_iso": None,
        "error_message": None,
        "is_simulated": False,
    }


def render(cfg=None, pipeline=None, esp_online=False, esp_data=None) -> None:
    """Risk haritası ve mikroklima takibi."""
    cfg = cfg or get_config()
    weather_service = get_weather_service(cfg)
    risk_service = get_risk_service(cfg)
    historical_service = get_historical_archive_service(cfg)

    st.markdown("## Risk haritası ve iklim takibi")
    st.markdown(
        '<div class="muted">Seçilen konum için hava durumu ve risk özetini gösterir.</div>',
        unsafe_allow_html=True,
    )

    loc_cfg = cfg.config.get("location", {})
    if "garden_lat" not in st.session_state:
        st.session_state["garden_lat"] = float(loc_cfg.get("latitude", 40.4326))
    if "garden_lon" not in st.session_state:
        st.session_state["garden_lon"] = float(loc_cfg.get("longitude", 29.1578))
    if "garden_name" not in st.session_state:
        st.session_state["garden_name"] = str(loc_cfg.get("name", "Gemlik Zeytin Havzası, Bursa"))

    lat = st.session_state["garden_lat"]
    lon = st.session_state["garden_lon"]
    loc_name = st.session_state["garden_name"]

    if cfg.feature_enabled("enable_esp32"):
        if esp_data is None:
            from services.esp32_service import get_esp32_service

            esp_data = get_esp32_service(cfg).get_telemetry(simulate=False)
    else:
        esp_data = _offline_telemetry()

    with st.spinner("Veriler güncelleniyor..."):
        weather_data = weather_service.get_forecast(lat=lat, lon=lon)
        risk_res = risk_service.evaluate_dual_risk(weather_data=weather_data, esp_data=esp_data)
        incubation_timeline = historical_service.get_incubation_timeline(lat=lat, lon=lon)

    overall = risk_res["overall"]
    peacock = risk_res["peacock"]
    mite = risk_res["mite"]

    col_hdr1, col_hdr2 = st.columns([3, 1])
    with col_hdr1:
        st.markdown(f"**Konum:** {loc_name} ({lat:.4f}°N, {lon:.4f}°E)")
    with col_hdr2:
        if st.button("Gemlik merkeze dön"):
            st.session_state["garden_lat"] = float(loc_cfg.get("latitude", 40.4326))
            st.session_state["garden_lon"] = float(loc_cfg.get("longitude", 29.1578))
            st.session_state["garden_name"] = str(loc_cfg.get("name", "Gemlik Zeytin Havzası, Bursa"))
            st.rerun()

    col_map, col_cards = st.columns([8, 4])
    with col_map:
        m = folium.Map(location=[lat, lon], zoom_start=12, tiles=None, control_scale=True)
        folium.TileLayer(
            tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Topo_Map/MapServer/tile/{z}/{y}/{x}",
            attr="Esri",
            name="Topoğrafya",
            max_zoom=19,
        ).add_to(m)
        folium.TileLayer(
            tiles="https://tile.openstreetmap.org/{z}/{x}/{y}.png",
            attr="OpenStreetMap",
            name="OpenStreetMap",
            max_zoom=19,
        ).add_to(m)

        color_scheme = _get_risk_colors(overall["level"])
        radius_meters = float(overall.get("risk_radius_km", 2.5)) * 1000.0
        folium.Circle(
            location=[lat, lon],
            radius=radius_meters,
            color=color_scheme["stroke"],
            fill=True,
            fill_color=color_scheme["fill"],
            fill_opacity=0.22,
            weight=2,
            tooltip=f"Risk tamponu: {overall['risk_radius_km']} km ({overall['title']})",
        ).add_to(m)
        folium.Marker(
            location=[lat, lon],
            tooltip=loc_name,
            icon=folium.Icon(color="green", icon="leaf", prefix="fa"),
        ).add_to(m)
        folium.LayerControl().add_to(m)

        map_output = st_folium(m, width="100%", height=480, returned_objects=["last_clicked"])
        if map_output and map_output.get("last_clicked"):
            click_lat = round(map_output["last_clicked"]["lat"], 4)
            click_lon = round(map_output["last_clicked"]["lng"], 4)
            if click_lat != lat or click_lon != lon:
                st.session_state["garden_lat"] = click_lat
                st.session_state["garden_lon"] = click_lon
                st.session_state["garden_name"] = f"Seçilen konum ({click_lat:.2f}°, {click_lon:.2f}°)"
                st.rerun()

        st.markdown(
            '<div class="muted">Haritada bir noktaya tıklayarak konumu değiştirebilirsiniz.</div>',
            unsafe_allow_html=True,
        )

    with col_cards:
        _risk_card("Halkalı leke riski", peacock)
        _risk_card("Zeytin pas akarı riski", mite)
        _metric_card(
            "Hava durumu",
            [
                ("Sıcaklık", f"{weather_data['current']['temperature']} °C"),
                ("Nem", f"%{weather_data['current']['humidity']}"),
                ("48 saat yağış", f"{weather_data['forecast48h']['total_rain_mm']} mm"),
            ],
        )
        if cfg.feature_enabled("enable_esp32"):
            esp_status = "Bağlı" if esp_data.get("is_online") else "Bağlı değil"
            esp_temp = f"{esp_data['temperature']} °C" if esp_data.get("is_online") else "-"
            esp_hum = f"%{esp_data['humidity']}" if esp_data.get("is_online") else "-"
            _metric_card("Saha istasyonu", [("Durum", esp_status), ("Sıcaklık", esp_temp), ("Nem", esp_hum)])

    st.markdown("### Kuluçka takibi (son 60 gün)")
    events = (incubation_timeline or {}).get("infection_events", [])
    if not events:
        st.markdown(
            f'<div class="notice">{(incubation_timeline or {}).get("message", "Belirgin bir risk olayı görünmüyor.")}</div>',
            unsafe_allow_html=True,
        )
    else:
        for e in events[:5]:
            st.markdown(
                f"""
                <div class="status-card">
                    <div style="font-weight:600;">{e.get('date', '-')} — {e.get('level', '').upper()}</div>
                    <div class="muted">{e.get('message', '')}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown(
        f'<div class="notice">{cfg.guidance_for("healthy").get("disclaimer", "")}</div>',
        unsafe_allow_html=True,
    )


def _risk_card(title: str, risk: dict) -> None:
    st.markdown(
        f"""
        <div class="status-card">
            <div style="font-weight:600; margin-bottom:4px;">{title}</div>
            <div style="font-weight:600; margin-bottom:6px;">%{risk.get('score', 0)} — {risk.get('title', '')}</div>
            <div class="muted">{risk.get('description', '')}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _metric_card(title: str, rows: list[tuple[str, str]]) -> None:
    body = "".join(
        f'<div style="display:flex; justify-content:space-between; margin-top:4px;"><span class="muted">{k}</span><span>{v}</span></div>'
        for k, v in rows
    )
    st.markdown(
        f"""
        <div class="status-card">
            <div style="font-weight:600; margin-bottom:6px;">{title}</div>
            {body}
        </div>
        """,
        unsafe_allow_html=True,
    )
