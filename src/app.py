"""
Argon-Bilig — Streamlit giriş noktası.
"""

import streamlit as st

from config.config_manager import get_config
from core.pipeline import get_pipeline
from ui.styles import apply_custom_theme, render_brand_header, safe_text
from ui import tab_diagnosis, tab_settings

st.set_page_config(
    page_title="Argon-Bilig | Zeytin Teşhis",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_custom_theme()
cfg = get_config()


@st.cache_resource
def _cached_pipeline():
    return get_pipeline()


@st.cache_data(ttl=15)
def _station_telemetry():
    """Saha istasyonu telemetrisini kısa süre önbelleğe alarak her rerun'da ağ isteğini önler."""
    from services.esp32_service import get_esp32_service

    return get_esp32_service(get_config()).get_telemetry(simulate=False)


def _render_rehber(active_cfg):
    st.markdown("## Rehber")
    st.markdown(
        '<div class="muted">Hastalıklar için kültürel önlemler ve yönlendirme bilgileri.</div>',
        unsafe_allow_html=True,
    )
    st.markdown("")

    for key in ("healthy", "peacock", "mite"):
        info = active_cfg.guidance_for(key)
        title = info.get("title", key)
        cultural = info.get("cultural", "")
        redirect = info.get("redirect", "")
        st.markdown(
            f"""
            <div class="status-card">
                <div style="font-weight:600; margin-bottom:6px;">{safe_text(title)}</div>
                <div class="muted"><strong>Kültürel önlem:</strong> {safe_text(cultural)}</div>
                <div class="muted" style="margin-top:4px;"><strong>Yönlendirme:</strong> {safe_text(redirect)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### Çeşit profili")
    cultivar = active_cfg.active_cultivar
    st.markdown(
        f"""
        <div class="status-card">
            <div style="font-weight:600;">{safe_text(cultivar.get('name', '-'))}</div>
            <div class="muted">{safe_text(cultivar.get('scientific_name', ''))}</div>
            <div class="muted" style="margin-top:4px;">Soğuklama ihtiyacı: {safe_text(cultivar.get('chilling_hours', '-'))} saat</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    disclaimer = active_cfg.guidance_for("healthy").get("disclaimer", "")
    st.markdown(
        f'<div class="notice">{safe_text(disclaimer)}</div>',
        unsafe_allow_html=True,
    )


esp_online = False
esp_data = None
if cfg.feature_enabled("enable_esp32"):
    esp_data = _station_telemetry()
    esp_online = bool(esp_data.get("is_online"))

with st.sidebar:
    render_brand_header(is_esp_online=esp_online)
    page = st.radio(
        "Gezinme",
        ["Teşhis", "Rehber", "Ayarlar"],
        label_visibility="collapsed",
    )
    version = st.radio(
        "Arayüz sürümü",
        ["v1", "v2"],
        format_func=lambda v: "v1 — Rapor düzeni" if v == "v1" else "v2 — Gelişmiş görünüm",
        key="ui_version",
        horizontal=True,
    )
    st.markdown("---")
    st.markdown(f"**{cfg.active_cultivar.get('name', 'Gemlik (Trilye)')}**")

    if cfg.feature_enabled("enable_esp32") and not esp_online:
        st.markdown(
            '<div class="muted">Saha istasyonu: <span class="status-warn">Bağlı değil</span></div>',
            unsafe_allow_html=True,
        )

if page == "Teşhis":
    pipeline = _cached_pipeline()
    if version == "v2":
        from ui import tab_diagnosis_v2

        tab_diagnosis_v2.render(cfg, pipeline)
    else:
        tab_diagnosis.render(cfg, pipeline)
elif page == "Rehber":
    _render_rehber(cfg)
    if cfg.feature_enabled("enable_map"):
        st.markdown("---")
        from ui import tab_map

        pipeline = _cached_pipeline()
        tab_map.render(cfg, pipeline, esp_online, esp_data=esp_data)
else:
    pipeline = _cached_pipeline()
    tab_settings.render(cfg, pipeline)
