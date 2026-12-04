"""
ui_components.py

Reusable, XSS-safe UI components and Academic Light CSS for FaceAttend.
All HTML emitted to st.markdown avoids 4-space indentation so CommonMark
never misinterprets HTML tags as indented code blocks.
"""

import html
import streamlit as st


def inject_academic_theme():
    """Inject clean Academic Light CSS (Navy sidebar + crisp white cards)."""
    st.markdown(
        """<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

:root {
    --bg-canvas:    #f8fafc;
    --bg-card:      #ffffff;
    --bg-subtle:    #f1f5f9;
    --navy:         #0f2942;
    --primary:      #1d4ed8;
    --primary-soft: #eff6ff;
    --green:        #15803d;
    --green-soft:   #dcfce7;
    --red:          #b91c1c;
    --red-soft:     #fee2e2;
    --amber:        #b45309;
    --border:       #e2e8f0;
    --border-input: #cbd5e1;
    --text:         #0f172a;
    --muted:        #64748b;
}

html, body, [class*="css"], .stApp {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
    background-color: var(--bg-canvas) !important;
    color: var(--text) !important;
}

#MainMenu, footer, [data-testid="stToolbar"] { visibility: hidden !important; }
header[data-testid="stHeader"] { background: transparent !important; }
.block-container { padding: 1.25rem 2.25rem 3rem !important; max-width: 1380px !important; }

/* ── Academic Navy Sidebar ── */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f2942 0%, #0a1d30 100%) !important;
    border-right: 1px solid #1e3a5f !important;
}
section[data-testid="stSidebar"] * {
    color: #e2e8f0 !important;
}
section[data-testid="stSidebar"] .stRadio div[role="radiogroup"] {
    gap: 6px !important;
}
section[data-testid="stSidebar"] .stRadio div[role="radiogroup"] > label {
    padding: 10px 14px !important;
    border-radius: 10px !important;
    font-size: 0.9rem !important;
    font-weight: 500 !important;
    border: 1px solid transparent !important;
    transition: background 0.15s ease, border-color 0.15s ease;
}
section[data-testid="stSidebar"] .stRadio div[role="radiogroup"] > label:hover {
    background: rgba(255, 255, 255, 0.08) !important;
}
section[data-testid="stSidebar"] .stRadio div[role="radiogroup"] > label:has(input:checked) {
    background: rgba(59, 130, 246, 0.28) !important;
    border: 1px solid rgba(96, 165, 250, 0.55) !important;
    font-weight: 700 !important;
    color: #ffffff !important;
}

.sidebar-brand {
    padding: 8px 4px 18px;
    border-bottom: 1px solid rgba(255, 255, 255, 0.12);
    margin-bottom: 16px;
}
.sidebar-brand-title {
    font-size: 1.2rem;
    font-weight: 800;
    color: #ffffff !important;
    letter-spacing: -0.02em;
}
.sidebar-brand-sub {
    font-size: 0.72rem;
    color: #93c5fd !important;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    font-weight: 600;
    margin-top: 2px;
}
.sidebar-nav-label {
    font-size: 0.68rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #94a3b8 !important;
    margin: 8px 0 6px;
}
.sidebar-engine-box {
    margin-top: 16px;
    padding: 12px 14px;
    border-radius: 10px;
    background: rgba(255, 255, 255, 0.06);
    border: 1px solid rgba(255, 255, 255, 0.12);
}
.sidebar-engine-title {
    font-size: 0.76rem;
    font-weight: 700;
    color: #86efac !important;
}
.sidebar-engine-sub {
    font-size: 0.72rem;
    color: #cbd5e1 !important;
    margin-top: 2px;
}

/* ── Page Header Banner ── */
.campus-header {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 18px 24px;
    margin-bottom: 20px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    flex-wrap: wrap;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
}
.campus-title {
    font-size: 1.35rem;
    font-weight: 800;
    color: var(--navy);
    letter-spacing: -0.02em;
}
.campus-sub {
    font-size: 0.82rem;
    color: var(--muted);
    margin-top: 2px;
}
.campus-pill {
    background: var(--primary-soft);
    color: var(--primary);
    border: 1px solid #bfdbfe;
    border-radius: 999px;
    padding: 6px 14px;
    font-size: 0.78rem;
    font-weight: 600;
    white-space: nowrap;
}

/* ── KPI Cards ── */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 16px;
    margin-bottom: 20px;
}
.kpi-grid.cols-3 {
    grid-template-columns: repeat(3, minmax(0, 1fr));
}
.kpi-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 18px 20px;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    border-top: 3px solid var(--primary);
}
.kpi-card.green  { border-top-color: #16a34a; }
.kpi-card.red    { border-top-color: #dc2626; }
.kpi-card.amber  { border-top-color: #d97706; }
.kpi-card.navy   { border-top-color: var(--navy); }
.kpi-label {
    font-size: 0.74rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--muted);
}
.kpi-value {
    font-size: 2rem;
    font-weight: 800;
    color: var(--navy);
    line-height: 1.15;
    margin: 6px 0 4px;
}
.kpi-note {
    font-size: 0.78rem;
    color: var(--muted);
}

/* ── Section Panel & Rows ── */
.panel {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 18px 20px;
    margin-bottom: 18px;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
}
.panel-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    padding-bottom: 12px;
    margin-bottom: 12px;
    border-bottom: 1px solid var(--border);
}
.panel-title {
    font-size: 0.96rem;
    font-weight: 700;
    color: var(--navy);
}
.panel-badge {
    font-size: 0.74rem;
    font-weight: 700;
    padding: 3px 10px;
    border-radius: 999px;
    background: var(--bg-subtle);
    color: var(--navy);
    white-space: nowrap;
}
.panel-badge.green { background: var(--green-soft); color: var(--green); }
.panel-badge.red   { background: var(--red-soft); color: var(--red); }

.att-row {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 11px 14px;
    border-radius: 10px;
    background: var(--bg-canvas);
    border: 1px solid var(--border);
    margin-bottom: 8px;
}
.att-row:last-child { margin-bottom: 0; }
.att-avatar {
    width: 36px;
    height: 36px;
    border-radius: 9px;
    background: var(--navy);
    color: #ffffff;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 0.82rem;
    font-weight: 700;
    flex-shrink: 0;
}
.att-avatar.present { background: #15803d; }
.att-avatar.absent  { background: #b91c1c; }
.att-name {
    font-size: 0.9rem;
    font-weight: 700;
    color: var(--text);
}
.att-meta {
    font-size: 0.76rem;
    color: var(--muted);
}
.att-right {
    margin-left: auto;
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
}
.pill {
    font-size: 0.72rem;
    font-weight: 700;
    padding: 3px 10px;
    border-radius: 999px;
    white-space: nowrap;
}
.pill.present { background: var(--green-soft); color: var(--green); }
.pill.absent  { background: var(--red-soft); color: var(--red); }
.pill.neutral { background: #ffffff; border: 1px solid var(--border); color: var(--muted); }

.empty-box {
    text-align: center;
    padding: 26px 16px;
    color: var(--muted);
    font-size: 0.86rem;
}
.empty-box strong {
    display: block;
    color: var(--navy);
    font-size: 0.95rem;
    margin-bottom: 4px;
}

/* ── Input & Container Polish ── */
.stTextInput input, .stDateInput input, [data-baseweb="select"] > div {
    background-color: #ffffff !important;
    border: 1px solid var(--border-input) !important;
    border-radius: 8px !important;
}
.stTextInput input:focus, .stDateInput input:focus {
    border-color: var(--primary) !important;
    box-shadow: 0 0 0 2px rgba(29, 78, 216, 0.14) !important;
}
[data-testid="stVerticalBlockBorderWrapper"] {
    background: var(--bg-card) !important;
    border-color: var(--border) !important;
    border-radius: 14px !important;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04) !important;
}

.progress-track {
    width: 100%;
    height: 8px;
    background: rgba(255, 255, 255, 0.18);
    border-radius: 999px;
    overflow: hidden;
    margin-top: 6px;
}
.progress-fill {
    height: 100%;
    background: #38bdf8;
    border-radius: 999px;
}

/* ── Mobile & Tablet Responsiveness ── */
@media (max-width: 900px) {
    .block-container { padding: 0.9rem 1rem 2rem !important; }
    .kpi-grid, .kpi-grid.cols-3 {
        grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
        gap: 10px !important;
    }
    .campus-header { padding: 14px 16px; }
    .campus-title { font-size: 1.15rem; }
}
@media (max-width: 540px) {
    .kpi-grid, .kpi-grid.cols-3 {
        grid-template-columns: 1fr !important;
    }
    .att-row {
        flex-wrap: wrap;
    }
    .att-right {
        margin-left: 48px;
        width: 100%;
    }
}
</style>""",
        unsafe_allow_html=True,
    )


def render_header(title, subtitle, right_pill):
    html_str = (
        '<div class="campus-header">'
        f'<div><div class="campus-title">{html.escape(str(title))}</div>'
        f'<div class="campus-sub">{html.escape(str(subtitle))}</div></div>'
        f'<div class="campus-pill">{html.escape(str(right_pill))}</div>'
        "</div>"
    )
    st.markdown(html_str, unsafe_allow_html=True)


def render_kpi_grid(cards, cols=4):
    grid_cls = "kpi-grid cols-3" if cols == 3 else "kpi-grid"
    items_html = []
    for c in cards:
        tone = html.escape(c.get("tone", "navy"))
        label = html.escape(str(c["label"]))
        value = html.escape(str(c["value"]))
        note = html.escape(str(c.get("note", "")))
        items_html.append(
            f'<div class="kpi-card {tone}">'
            f'<div class="kpi-label">{label}</div>'
            f'<div class="kpi-value">{value}</div>'
            f'<div class="kpi-note">{note}</div>'
            "</div>"
        )
    st.markdown(f'<div class="{grid_cls}">{"".join(items_html)}</div>', unsafe_allow_html=True)


def _initials(name):
    parts = [w[0].upper() for w in str(name).split()[:2] if w]
    return "".join(parts) or "?"


def build_student_row_html(name, meta, status_label, status_tone="present", extra_pills=None):
    """Build a single-line HTML string for a student row (safe from CommonMark code blocks)."""
    safe_name = html.escape(str(name))
    safe_meta = html.escape(str(meta))
    safe_status = html.escape(str(status_label))
    safe_tone = "present" if status_tone == "present" else "absent"
    initials = html.escape(_initials(name))

    extras_html = ""
    if extra_pills:
        extras_html = "".join(
            f'<span class="pill neutral">{html.escape(str(p))}</span>' for p in extra_pills
        )

    return (
        '<div class="att-row">'
        f'<div class="att-avatar {safe_tone}">{initials}</div>'
        f'<div><div class="att-name">{safe_name}</div><div class="att-meta">{safe_meta}</div></div>'
        f'<div class="att-right">{extras_html}<span class="pill {safe_tone}">{safe_status}</span></div>'
        "</div>"
    )


def render_panel(title, badge_text="", badge_tone="", body_html="", empty_title="", empty_desc=""):
    """Render a complete .panel card in a single st.markdown call so its children wrap properly."""
    badge_cls = f"panel-badge {html.escape(badge_tone)}".strip()
    badge_html = f'<span class="{badge_cls}">{html.escape(str(badge_text))}</span>' if badge_text else ""

    if not body_html and empty_title:
        body_html = (
            f'<div class="empty-box"><strong>{html.escape(empty_title)}</strong>'
            f"{html.escape(empty_desc)}</div>"
        )

    panel_html = (
        '<div class="panel">'
        '<div class="panel-header">'
        f'<div class="panel-title">{html.escape(str(title))}</div>'
        f"{badge_html}"
        "</div>"
        f"{body_html}"
        "</div>"
    )
    st.markdown(panel_html, unsafe_allow_html=True)


def render_panel_header_inline(title, badge_text="", badge_tone=""):
    """Header markup for use inside st.container(border=True) around native Streamlit charts."""
    badge_cls = f"panel-badge {html.escape(badge_tone)}".strip()
    badge_html = f'<span class="{badge_cls}">{html.escape(str(badge_text))}</span>' if badge_text else ""
    st.markdown(
        '<div class="panel-header">'
        f'<div class="panel-title">{html.escape(str(title))}</div>'
        f"{badge_html}"
        "</div>",
        unsafe_allow_html=True,
    )
