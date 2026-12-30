"""v2 Teşhis ekranı: HTML prototipindeki çoklu fotoğraf ve sonuç kartı özellikleri."""

from __future__ import annotations

import cv2
import numpy as np
import streamlit as st

from ui.diagnosis_v2_helpers import (
    MAX_PHOTOS,
    MAX_PHOTOS_WARNING,
    default_visual_mode,
    model_status_label,
    render_isolated_view,
    render_meta_line,
    render_overlay_view,
    render_probability_bars,
)
from ui.styles import safe_text

_DEFAULT_DISCLAIMER = "Bu uygulama teşhis amaçlıdır; ilaç veya doz önerisi vermez."


def _file_id(uploaded_file) -> str:
    fid = getattr(uploaded_file, "file_id", None)
    return str(fid) if fid is not None else f"{uploaded_file.name}:{getattr(uploaded_file, 'size', 0)}"


def _decode_uploaded(uploaded_file) -> np.ndarray | None:
    data = np.frombuffer(uploaded_file.getvalue(), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def render(cfg, pipeline) -> None:
    st.markdown("## Teşhis")
    st.markdown(
        '<div class="muted">Yaprak fotoğraflarını yükleyin (en fazla 5), toplu analiz edin ve '
        "sonuç kartlarını inceleyin.</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="muted">{safe_text(model_status_label(cfg, pipeline))}</div>',
        unsafe_allow_html=True,
    )
    st.markdown("")

    uploader_key = f"v2_uploader_{st.session_state.get('v2_uploader_nonce', 0)}"
    uploaded = st.file_uploader(
        "Yaprak fotoğrafları",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True,
        label_visibility="collapsed",
        key=uploader_key,
    )
    files = list(uploaded or [])
    if len(files) > MAX_PHOTOS:
        st.warning(MAX_PHOTOS_WARNING)
        return

    sensitive = st.checkbox(
        "Lezyon gösterimini hassaslaştır (daha fazla kırmızı)",
        value=default_visual_mode(cfg) == "sensitive",
        key="v2_sensitive",
    )
    visual_mode = "sensitive" if sensitive else "balanced"
    results = st.session_state.setdefault("v2_results", {})

    col1, col2 = st.columns(2)
    with col1:
        analyze = st.button(
            "Analiz et", disabled=not files, use_container_width=True, key="v2_analyze"
        )
    with col2:
        clear = st.button(
            "Temizle",
            disabled=not files and not results,
            use_container_width=True,
            key="v2_clear",
        )

    if clear:
        st.session_state["v2_results"] = {}
        st.session_state["v2_uploader_nonce"] = st.session_state.get("v2_uploader_nonce", 0) + 1
        st.rerun()

    if analyze and files:
        progress = st.progress(0.0)
        total = len(files)
        for index, uploaded_file in enumerate(files):
            key = (_file_id(uploaded_file), visual_mode)
            if key not in results:
                image = _decode_uploaded(uploaded_file)
                if image is None:
                    results[key] = {
                        "type": "unknown",
                        "leaves": [],
                        "leaf_results": [],
                        "probabilities": {},
                        "guidance": {},
                    }
                else:
                    results[key] = pipeline.diagnose(image, lesion_visual_mode=visual_mode)
            progress.progress((index + 1) / total)

    rendered_any = False
    for uploaded_file in files:
        fid = _file_id(uploaded_file)
        key = (fid, visual_mode)
        if key not in results:
            continue
        result = results[key]
        image = _decode_uploaded(uploaded_file)
        st.markdown(f"#### {safe_text(uploaded_file.name)}")
        if image is None:
            st.markdown(
                '<div class="status-card"><span class="status-warn">Görsel okunamadı.</span></div>',
                unsafe_allow_html=True,
            )
            rendered_any = True
            continue

        view = st.radio(
            "Görünüm",
            ["Boyalı", "İzole"],
            horizontal=True,
            key=f"v2_view_{fid}",
        )
        if view == "İzole":
            shown = render_isolated_view(image, result.get("leaves", []) or [])
            caption = "İzole görünüm"
        else:
            shown = render_overlay_view(image, result)
            caption = "Boyalı görünüm"
        st.image(cv2.cvtColor(shown, cv2.COLOR_BGR2RGB), caption=caption, use_container_width=True)

        if result.get("type") == "unknown":
            st.markdown(
                '<div class="status-card"><span class="status-warn">Yaprak algılanamadı.</span>'
                '<div class="muted" style="margin-top:6px;">Daha net, tek yaprak içeren bir '
                "fotoğrafla yeniden deneyin.</div></div>",
                unsafe_allow_html=True,
            )
            rendered_any = True
            continue

        guidance = result.get("guidance", {}) or {}
        st.markdown(
            f'<div class="status-card">'
            f'<div style="font-weight:600;">{safe_text(result.get("disease", ""))}</div>'
            f'<div style="font-weight:600;margin-bottom:8px;">Güven: %{float(result.get("confidence", 0.0)):.1f}</div>'
            f'{render_probability_bars(result.get("probabilities", {}) or {})}'
            f'<div class="muted" style="margin-top:8px;">{safe_text(render_meta_line(result))}</div>'
            f"</div>",
            unsafe_allow_html=True,
        )

        leaf_results = result.get("leaf_results", []) or []
        if len(leaf_results) > 1:
            rows = []
            for item in leaf_results:
                rows.append(
                    f'<div class="muted"><strong>Yaprak {int(item.get("index", 0))}</strong> · '
                    f'{safe_text(item.get("disease", ""))} · %{float(item.get("confidence", 0.0)):.1f} · '
                    f'lezyon %{float(item.get("severity", 0.0)):.1f}</div>'
                )
            st.markdown("".join(rows), unsafe_allow_html=True)

        cultural = guidance.get("cultural", "")
        redirect = guidance.get("redirect", "")
        if cultural or redirect:
            st.markdown(
                f'<div class="status-card">'
                f'<div class="muted"><strong>Kültürel önlem:</strong> {safe_text(cultural)}</div>'
                f'<div class="muted" style="margin-top:4px;"><strong>Yönlendirme:</strong> {safe_text(redirect)}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )

        st.markdown(
            f'<div class="notice">{safe_text(guidance.get("disclaimer") or _DEFAULT_DISCLAIMER)}</div>',
            unsafe_allow_html=True,
        )
        rendered_any = True

    if not rendered_any:
        if files:
            st.markdown(
                '<div class="notice">Analiz için "Analiz et" düğmesine basın.</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="notice">Yaprak fotoğrafı seçin. Tek seferde en fazla 5 fotoğraf yükleyebilirsiniz.</div>',
                unsafe_allow_html=True,
            )
