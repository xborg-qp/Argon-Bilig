"""
Ayarlar sekmesi: sistem durumu ve kullanıcı ayarları.
"""

import streamlit as st

from ui.styles import safe_text


def _status_label(ok: bool) -> str:
    return '<span class="status-ok">Hazır</span>' if ok else '<span class="status-bad">Eksik</span>'


def render(cfg, pipeline=None):
    st.markdown("## Ayarlar")
    st.markdown(
        '<div class="muted">Uygulama durumu ve tercihleri buradan yönetebilirsiniz.</div>',
        unsafe_allow_html=True,
    )
    st.markdown("")

    # --- Sistem durumu ---
    st.markdown("### Sistem durumu")
    models_dir = cfg.models_dir()
    hf = cfg.huggingface_config
    yolo_name = hf.get("yolo_filename", "yolov8_zeytin_seg.onnx")
    clf_name = hf.get("classifier_filename", "efficientnet_classifier.onnx")
    yolo_ok = (models_dir / yolo_name).exists()
    clf_ok = (models_dir / clf_name).exists()

    provider = "Henüz yüklenmedi (ilk analizde hazırlanır)"
    if pipeline is not None:
        providers = getattr(pipeline, "providers", None)
        if providers:
            provider = providers[0]

    st.markdown(
        f"""
        <div class="status-card">
            <div style="margin-bottom:6px;"><strong>YOLO segmentasyon modeli:</strong> {_status_label(yolo_ok)} <span class="muted">({safe_text(yolo_name)})</span></div>
            <div style="margin-bottom:6px;"><strong>Hastalık sınıflandırma modeli:</strong> {_status_label(clf_ok)} <span class="muted">({safe_text(clf_name)})</span></div>
            <div style="margin-bottom:6px;"><strong>Model klasörü:</strong> <span class="muted">{safe_text(models_dir)}</span></div>
            <div><strong>Aktif sağlayıcı:</strong> <span class="muted">{safe_text(provider)}</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --- Görünüm tercihi ---
    st.markdown("### Görünüm tercihi")
    st.markdown(
        '<div class="muted">Lezyon işaretlemesinin ne kadar hassas görüneceğini seçin. Bu ayar yalnızca görsel işaretlemeyi etkiler; teşhis kararını değiştirmez.</div>',
        unsafe_allow_html=True,
    )
    current_mode = cfg.config.get("ui", {}).get("lesion_visual_mode", "balanced")
    mode_label = st.radio(
        "Lezyon gösterim hassasiyeti",
        options=["balanced", "sensitive"],
        format_func=lambda v: "Dengeli (önerilen)" if v == "balanced" else "Hassas (daha fazla alanı işaretler)",
        index=0 if current_mode != "sensitive" else 1,
        horizontal=True,
    )
    if st.button("Görünüm tercihini kaydet", key="save_visual_mode"):
        cfg.config.setdefault("ui", {})["lesion_visual_mode"] = mode_label
        cfg.save()
        st.success("Kaydedildi")

    st.markdown("---")

    # --- Kültürel önlemler & yönlendirme ---
    st.markdown("### Kültürel önlemler ve yönlendirme")
    st.markdown(
        '<div class="muted">Teşhis ekranında gösterilen bilgilendirme metinlerini düzenleyin.</div>',
        unsafe_allow_html=True,
    )

    disease_options = {
        "healthy": "Sağlıklı yaprak",
        "peacock": "Halkalı leke",
        "mite": "Zeytin pas akarı",
    }
    selected = st.selectbox(
        "Düzenlenecek durum",
        options=list(disease_options.keys()),
        format_func=lambda k: disease_options[k],
    )
    current = cfg.guidance_for(selected)
    disclaimer_value = cfg.guidance.get("disclaimer", "")

    with st.form(key=f"guidance_form_{selected}"):
        title = st.text_input("Başlık", value=current.get("title", ""))
        cultural = st.text_area("Kültürel önlem", value=current.get("cultural", ""), height=100)
        redirect = st.text_area("Yönlendirme", value=current.get("redirect", ""), height=80)
        disclaimer = st.text_input("Genel uyarı (tüm durumlar için ortak)", value=disclaimer_value)
        saved = st.form_submit_button("Bilgileri kaydet")
        if saved:
            cfg.update_guidance(selected, title, cultural, redirect, disclaimer=disclaimer)
            st.success("Kaydedildi")

    st.markdown("---")

    # --- Çeşit & biyolojik eşikler ---
    st.markdown("### Çeşit ve biyolojik eşikler")
    cultivars = cfg.config.get("cultivars", {})
    presets = cultivars.get("presets", {})
    active_key = cultivars.get("active", "gemlik")
    preset_keys = list(presets.keys()) or ["gemlik"]

    new_active = st.selectbox(
        "Aktif çeşit",
        options=preset_keys,
        index=preset_keys.index(active_key) if active_key in preset_keys else 0,
        format_func=lambda k: presets.get(k, {}).get("name", k),
    )
    if new_active != active_key:
        cfg.set_active_cultivar(new_active)
        st.success("Kaydedildi")
        st.rerun()

    preset = presets.get(new_active, {})
    th = preset.get("thresholds", {})

    with st.form(key="cultivar_form"):
        st.markdown("**Halkalı leke risk eşikleri**")
        c1, c2 = st.columns(2)
        with c1:
            peacock_humidity_min = st.number_input("Nem eşiği (en az, %)", value=float(th.get("peacock_humidity_min", 85)), step=1.0)
            peacock_temp_min = st.number_input("Sıcaklık alt sınırı (°C)", value=float(th.get("peacock_temp_min", 10)), step=0.5)
        with c2:
            peacock_temp_max = st.number_input("Sıcaklık üst sınırı (°C)", value=float(th.get("peacock_temp_max", 20)), step=0.5)
            peacock_rain_trigger = st.number_input("Yağış tetikleyici (mm)", value=float(th.get("peacock_rain_trigger", 2.0)), step=0.1)

        st.markdown("**Zeytin pas akarı risk eşikleri**")
        m1, m2 = st.columns(2)
        with m1:
            mite_temp_min = st.number_input("Sıcaklık eşiği (en az, °C)", value=float(th.get("mite_temp_min", 22)), step=0.5)
            mite_humidity_max = st.number_input("Nem üst sınırı (%)", value=float(th.get("mite_humidity_max", 70)), step=1.0)
        with m2:
            mite_rain_suppression = st.number_input("Yağış baskılama eşiği (mm)", value=float(th.get("mite_rain_suppression", 5.0)), step=0.1)

        st.markdown("**Fenoloji ve soğuklama ihtiyacı**")
        chilling_hours = st.number_input(
            "Yıllık Kış Soğuklama Hedefi (<7.2°C saat)",
            value=int(preset.get("chilling_hours", 500)),
        )

        save_cultivar = st.form_submit_button("Eşikleri kaydet")
        if save_cultivar:
            target = cfg.config.setdefault("cultivars", {}).setdefault("presets", {}).setdefault(new_active, {})
            target["chilling_hours"] = int(chilling_hours)
            target.setdefault("thresholds", {}).update(
                {
                    "peacock_humidity_min": peacock_humidity_min,
                    "peacock_temp_min": peacock_temp_min,
                    "peacock_temp_max": peacock_temp_max,
                    "peacock_rain_trigger": peacock_rain_trigger,
                    "mite_temp_min": mite_temp_min,
                    "mite_humidity_max": mite_humidity_max,
                    "mite_rain_suppression": mite_rain_suppression,
                }
            )
            cfg.save()
            st.success("Kaydedildi")

    # --- Saha istasyonu (yalnızca bayrak açıksa) ---
    if cfg.feature_enabled("enable_esp32"):
        st.markdown("---")
        st.markdown("### Saha istasyonu")
        st.markdown(
            '<div class="muted">ESP32 saha istasyonu bağlantı bilgileri.</div>',
            unsafe_allow_html=True,
        )

        station = cfg.config.get("station", {})
        with st.form(key="station_form"):
            node_path = st.text_input("Düğüm adı", value=station.get("node_path", "esp32_station"))
            polling = st.number_input(
                "Veri yenileme aralığı (saniye)",
                value=int(station.get("polling_interval_sec", 7)),
                min_value=2,
                max_value=120,
                step=1,
            )
            firebase_url = st.text_input(
                "Firebase veritabanı adresi (isteğe bağlı)",
                value=station.get("firebase_url", ""),
            )
            save_station = st.form_submit_button("Saha istasyonu ayarlarını kaydet")
            if save_station:
                s = cfg.config.setdefault("station", {})
                s["node_path"] = node_path
                s["polling_interval_sec"] = int(polling)
                s["firebase_url"] = firebase_url
                cfg.save()
                st.success("Kaydedildi")
