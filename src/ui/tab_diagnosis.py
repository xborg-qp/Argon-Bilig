"""
Teşhis sekmesi: yaprak görseli yükleme ve sonuç gösterimi.
"""

import cv2
import numpy as np
import streamlit as st

from core.cv_engine import draw_diagnosis_overlay
from ui.leaf_detail import render_leaf_views
from ui.styles import safe_text


def render(cfg, pipeline):
    st.markdown("## Teşhis")
    st.markdown(
        '<div class="muted">Yaprak görselini yükleyin, teşhis sonucunu inceleyin.</div>',
        unsafe_allow_html=True,
    )
    st.markdown("")

    uploaded_file = st.file_uploader(
        "Yaprak görseli",
        type=["jpg", "jpeg", "png", "webp"],
        label_visibility="collapsed",
    )

    if not uploaded_file:
        st.markdown(
            '<div class="notice">Bir yaprak fotoğrafı seçin. Mümkünse tek yaprağı net ve iyi ışıkta çekin.</div>',
            unsafe_allow_html=True,
        )
        return

    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if img_bgr is None:
        st.markdown(
            '<div class="notice">Görsel okunamadı. Lütfen farklı bir dosya deneyin.</div>',
            unsafe_allow_html=True,
        )
        return

    file_id = getattr(uploaded_file, "file_id", None)
    visual_mode = "balanced"
    ui_prefs = cfg.config.get("ui", {}) if hasattr(cfg, "config") else {}
    if ui_prefs.get("lesion_visual_mode") == "sensitive":
        visual_mode = "sensitive"

    # Yaprak seçimi gibi rerun'larda sonucu ve seçili yaprağı koru; yalnızca yeni
    # görsel, mod değişimi veya düğmeye basma durumunda yeniden çıkarım yap.
    cache = st.session_state.get("diagnosis_cache")
    cached_result = None
    if isinstance(cache, dict) and cache.get("file_id") == file_id and cache.get("visual_mode") == visual_mode:
        cached_result = cache.get("result")

    col_img, col_res = st.columns([1.1, 1], gap="large")

    with col_img:
        st.image(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), caption="Yüklenen görsel", use_container_width=True)
        analyze = st.button("Analiz et", use_container_width=True)

    with col_res:
        if analyze:
            with st.spinner("Analiz ediliyor..."):
                result = pipeline.diagnose(img_bgr, lesion_visual_mode=visual_mode)
            st.session_state["diagnosis_cache"] = {
                "file_id": file_id,
                "visual_mode": visual_mode,
                "result": result,
            }
        elif cached_result is not None:
            result = cached_result
        else:
            st.markdown(
                '<div class="notice">Analiz için "Analiz et" düğmesine basın.</div>',
                unsafe_allow_html=True,
            )
            return

    if result.get("type") == "unknown":
        st.markdown(
            '<div class="status-card"><span class="status-warn">Yaprak algılanamadı.</span>'
            '<div class="muted" style="margin-top:6px;">Daha net, tek yaprak içeren bir fotoğrafla yeniden deneyin.</div></div>',
            unsafe_allow_html=True,
        )
        return

    _render_result(img_bgr, result, file_id)

    disclaimer = result.get("guidance", {}).get("disclaimer") or "Bu uygulama teşhis amaçlıdır; ilaç veya doz önerisi vermez."
    st.markdown(
        f'<div class="notice">{safe_text(disclaimer)}</div>',
        unsafe_allow_html=True,
    )


def _render_result(img_bgr, result, file_id):
    leaves = result.get("leaves") or []
    leaf_results = result.get("leaf_results") or []

    primary_index = result.get("primary_index")
    if primary_index is None:
        # Geriye dönük uyumluluk: indeks yoksa ilk yaprağı vurgula.
        primary_index = 0

    annotated = draw_diagnosis_overlay(
        img_bgr,
        leaves,
        result.get("lesion_visual_mask", result.get("lesion_mask")),
        primary_index=int(primary_index),
    )
    st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), caption="Teşhis görseli", use_container_width=True)
    st.markdown(
        '<div class="muted">Lejant: <span style="color:#10b981;">Yeşil</span>: yaprak · '
        '<span style="color:#ef4444;">Kırmızı</span>: lezyon</div>',
        unsafe_allow_html=True,
    )

    st.markdown("")
    if len(leaf_results) > 1:
        st.markdown(f"**{len(leaf_results)} yaprak algılandı.**")

    for item in leaf_results:
        _render_leaf_summary(item)

    selected = _selected_leaf_index(leaf_results, file_id)
    if selected is not None:
        _render_leaf_detail(img_bgr, result, selected)


def _render_leaf_summary(res):
    disease = res.get("disease", "Bilinmiyor")
    confidence = float(res.get("confidence", 0.0))
    idx = int(res.get("index", 0))
    dtype = res.get("type", "unknown")
    label_color = "#10b981" if dtype == "healthy" else "#f59e0b"
    st.markdown(
        f'<div class="muted"><strong>Yaprak {idx}</strong> · <span style="color:{label_color};">{safe_text(disease)}</span> · %{confidence:.1f}</div>',
        unsafe_allow_html=True,
    )


def _selected_leaf_index(leaf_results, file_id):
    options = [int(r.get("index", 0)) for r in leaf_results]
    if not options:
        return None

    radio_key = "leaf_detail_radio"
    file_key = "leaf_detail_file_id"
    if st.session_state.get(file_key) != file_id:
        st.session_state[file_key] = file_id
        st.session_state[radio_key] = options[0]
    if st.session_state.get(radio_key) not in options:
        st.session_state[radio_key] = options[0]

    if len(options) > 1:
        selected = st.radio(
            "Detaylı incelemek için yaprak",
            options=options,
            format_func=lambda i: f"Yaprak {i}",
            horizontal=True,
            key=radio_key,
        )
        return int(selected)
    return options[0]


def _render_leaf_detail(img_bgr, result, selected_index):
    leaves = result.get("leaves") or []
    leaf_results = result.get("leaf_results") or []
    leaf = next((l for l in leaves if int(l.get("index", -1)) == int(selected_index)), None)
    leaf_result = next((r for r in leaf_results if int(r.get("index", -1)) == int(selected_index)), None)
    if leaf is None or leaf_result is None:
        return

    views = render_leaf_views(
        img_bgr,
        leaf,
        result.get("lesion_visual_mask"),
        result.get("lesion_mask"),
        pad=8,
    )

    st.markdown("")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.image(cv2.cvtColor(views["crop"], cv2.COLOR_BGR2RGB), caption=f"Yaprak {selected_index} kırpım", use_container_width=True)
    with c2:
        st.image(cv2.cvtColor(views["overlay"], cv2.COLOR_BGR2RGB), caption=f"Yaprak {selected_index} overlay", use_container_width=True)
    with c3:
        st.image(cv2.cvtColor(views["isolated"], cv2.COLOR_BGR2RGB), caption=f"Yaprak {selected_index} izole", use_container_width=True)

    guidance = leaf_result.get("guidance", {}) or {}
    disease = safe_text(leaf_result.get("disease", "Bilinmiyor"))
    dtype = leaf_result.get("type", "unknown")
    confidence = float(leaf_result.get("confidence", 0.0))
    severity = float(leaf_result.get("severity", 0.0))
    leaf_area = int(leaf.get("area", float(np.count_nonzero(leaf.get("mask")) if leaf.get("mask") is not None else 0)))
    lesion_mask = result.get("lesion_mask")
    lesion_area = 0
    mask = leaf.get("mask")
    if lesion_mask is not None and mask is not None:
        lesion_area = int(np.count_nonzero(cv2.bitwise_and(lesion_mask, mask)))
    lesion_confidence = float(leaf.get("lesion_confidence", 0.0))
    probs = leaf_result.get("probabilities", {}) or {}
    p_healthy = float(probs.get("healthy", 0.0))
    p_mite = float(probs.get("mite", 0.0))
    p_peacock = float(probs.get("peacock", 0.0))
    label_color = "#10b981" if dtype == "healthy" else "#f59e0b"

    st.markdown(
        f"""
        <div class="status-card">
            <div style="font-weight:600; font-size:1.05rem; margin-bottom:4px;">Yaprak {selected_index} · {disease}</div>
            <div style="color:{label_color}; font-weight:600; margin-bottom:8px;">Güven: %{confidence:.1f}</div>
            <div class="muted"><strong>Şiddet:</strong> %{severity:.2f}</div>
            <div class="muted"><strong>Yaprak alanı:</strong> {leaf_area} px</div>
            <div class="muted"><strong>Lezyon alanı:</strong> {lesion_area} px</div>
            <div class="muted"><strong>Lezyon güveni:</strong> %{lesion_confidence:.1f}</div>
            <div class="muted" style="margin-top:8px;"><strong>Olasılıklar:</strong> Sağlıklı %{p_healthy:.1f} · Akar/Zeytin güvesi %{p_mite:.1f} · Halkalı leke %{p_peacock:.1f}</div>
            <div class="muted" style="margin-top:8px;"><strong>Kültürel önlem:</strong> {safe_text(guidance.get('cultural', ''))}</div>
            <div class="muted" style="margin-top:4px;"><strong>Yönlendirme:</strong> {safe_text(guidance.get('redirect', ''))}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
