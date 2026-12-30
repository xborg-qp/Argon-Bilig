"""
Merkezi tema ve görsel stil tanımları.
"""

import html

import streamlit as st


def safe_text(value: object) -> str:
    """HTML içine gömülen kullanıcı/konfigürasyon metinlerini kaçışlar."""
    return html.escape(str(value), quote=True)

# Renk tokenları (slate-950 + emerald paleti)
BG = "#020617"
BG_ELEVATED = "#0f172a"
BG_SOFT = "#1e293b"
BORDER = "#334155"
TEXT = "#f8fafc"
MUTED = "#94a3b8"
ACCENT = "#10b981"
ACCENT_SOFT = "#064e3b"
DANGER = "#ef4444"
WARNING = "#f59e0b"


def apply_custom_theme():
    """Uygulama genelinde sade koyu temayı uygular."""
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

        :root {{
            --bg: {BG};
            --bg-elevated: {BG_ELEVATED};
            --bg-soft: {BG_SOFT};
            --border: {BORDER};
            --text: {TEXT};
            --muted: {MUTED};
            --accent: {ACCENT};
            --accent-soft: {ACCENT_SOFT};
        }}

        .stApp {{
            background-color: var(--bg);
            color: var(--text);
            font-family: 'Inter', -apple-system, sans-serif;
        }}

        [data-testid="stSidebar"] {{
            background-color: var(--bg-elevated);
            border-right: 1px solid var(--border);
        }}

        h1, h2, h3 {{
            color: var(--text) !important;
            font-weight: 600 !important;
            letter-spacing: -0.02em;
        }}

        [data-testid="stMetric"] {{
            background-color: var(--bg-elevated);
            border: 1px solid var(--border);
            padding: 16px 20px;
            border-radius: 8px;
        }}
        [data-testid="stMetricLabel"] {{
            color: var(--muted) !important;
            font-size: 0.8rem !important;
            font-weight: 500;
        }}
        [data-testid="stMetricValue"] {{
            color: var(--text) !important;
            font-size: 1.5rem !important;
            font-weight: 600;
        }}

        .stButton > button {{
            background-color: var(--accent) !important;
            color: #ffffff !important;
            border: none !important;
            border-radius: 6px !important;
            padding: 0.5rem 1rem !important;
            font-weight: 500 !important;
            width: 100%;
        }}
        .stButton > button:hover {{
            opacity: 0.92;
        }}

        [data-testid="stFileUploader"] {{
            background-color: var(--bg-elevated);
            border: 1px dashed var(--border);
            border-radius: 8px;
            padding: 10px;
        }}

        .status-card {{
            background-color: var(--bg-elevated);
            border: 1px solid var(--border);
            border-radius: 8px;
            padding: 16px 20px;
            margin-bottom: 12px;
        }}
        .status-ok {{ color: {ACCENT}; font-weight: 600; }}
        .status-warn {{ color: {WARNING}; font-weight: 600; }}
        .status-bad {{ color: {DANGER}; font-weight: 600; }}
        .muted {{ color: var(--muted); font-size: 0.9rem; }}
        .brand-title {{
            font-size: 1.6rem;
            font-weight: 700;
            color: var(--text);
            margin-bottom: 0.1rem;
        }}
        .brand-sub {{
            color: var(--muted);
            font-size: 0.9rem;
            margin-bottom: 1rem;
        }}
        .notice {{
            background-color: var(--bg-elevated);
            border-left: 3px solid var(--accent);
            padding: 10px 14px;
            border-radius: 4px;
            color: var(--muted);
            font-size: 0.9rem;
            margin-top: 8px;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_brand_header(is_esp_online: bool = False):
    """Marka başlığını ve isteğe bağlı saha bağlantısı durumunu gösterir."""
    st.markdown('<div class="brand-title">Argon-Bilig</div>', unsafe_allow_html=True)
    st.markdown('<div class="brand-sub">Zeytin yaprağı hastalık teşhisi</div>', unsafe_allow_html=True)
    if is_esp_online:
        st.markdown(
            '<div class="muted"><span class="status-ok">●</span> Saha istasyonu bağlı</div>',
            unsafe_allow_html=True,
        )
