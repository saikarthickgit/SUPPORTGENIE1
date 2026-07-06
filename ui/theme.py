"""Shared visual theme for the SupportGenie support platform.
"""
import streamlit as st

PRIORITY_COLORS = {
    "High": "#EF4444",
    "Medium": "#F97316",
    "Low": "#22C55E",
}

STATUS_COLORS = {
    "Open": "#3B82F6",
    "In Progress": "#A855F7",
    "Resolved": "#22C55E",
    "Closed": "#6B7280",
}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
    --bg-0: #0E1015;
    --bg-1: #161922;
    --bg-2: #1E212C;
    --border: rgba(255,255,255,0.08);
    --accent: #4F7CFF;
    --accent-soft: rgba(79,124,255,0.12);
    --text: #E7E9EE;
    --text-muted: #8B90A0;
}

html, body, [class*="css"] { font-family: 'Inter', -apple-system, sans-serif !important; }

.stApp { background: var(--bg-0); }

section[data-testid="stSidebar"] {
    background: var(--bg-1);
    border-right: 1px solid var(--border);
}

.page-title {
    font-size: 1.7rem;
    font-weight: 800;
    color: var(--text);
    margin-bottom: 2px;
}
.page-sub { color: var(--text-muted); font-size: 0.92rem; margin-bottom: 22px; }

/* ---- Stat cards ---- */
.stat-card {
    background: var(--bg-1);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 16px 18px;
    height: 100%;
}
.stat-icon { font-size: 1.3rem; margin-bottom: 6px; }
.stat-value { font-size: 1.7rem; font-weight: 800; color: var(--text); line-height: 1.1; }
.stat-label { color: var(--text-muted); font-size: 0.78rem; font-weight: 600; letter-spacing: 0.03em; text-transform: uppercase; margin-top: 4px; }

/* ---- Badges ---- */
.badge {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.02em;
}

/* ---- Ticket row / card ---- */
.ticket-row {
    background: var(--bg-1);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 12px 16px;
    margin-bottom: 8px;
}
.ticket-row.selected { border-color: var(--accent); background: var(--accent-soft); }
.ticket-id { font-family: 'JetBrains Mono', monospace; color: var(--text-muted); font-size: 0.78rem; }
.ticket-row-title { font-weight: 600; color: var(--text); }
.ticket-meta { color: var(--text-muted); font-size: 0.8rem; }

/* ---- Field card (ticket detail) ---- */
.field-card {
    background: var(--bg-1);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 14px 18px;
    margin-bottom: 10px;
}
.field-label { font-size: 0.68rem; font-weight: 700; letter-spacing: 0.1em; text-transform: uppercase; color: var(--text-muted); margin-bottom: 4px; }
.field-value { color: var(--text); font-size: 0.95rem; }

/* ---- Timeline ---- */
.timeline-item { display: flex; gap: 10px; padding: 8px 0; border-bottom: 1px solid var(--border); }
.timeline-dot { width: 8px; height: 8px; border-radius: 50%; background: var(--accent); margin-top: 6px; flex-shrink: 0; }
.timeline-event { font-weight: 600; color: var(--text); font-size: 0.88rem; }
.timeline-detail { color: var(--text-muted); font-size: 0.82rem; }
.timeline-time { color: var(--text-muted); font-size: 0.74rem; font-family: 'JetBrains Mono', monospace; }

/* ---- Notes ---- */
.note-card { background: var(--bg-2); border: 1px solid var(--border); border-radius: 10px; padding: 10px 14px; margin-bottom: 8px; }
.note-author { font-weight: 700; font-size: 0.82rem; color: var(--text); }
.note-time { color: var(--text-muted); font-size: 0.72rem; }
.note-text { color: var(--text); font-size: 0.88rem; margin-top: 4px; }

/* ---- Confidence bar ---- */
.confidence-track { background: var(--bg-2); border-radius: 999px; height: 6px; overflow: hidden; margin-top: 6px; }
.confidence-fill { background: var(--accent); height: 100%; }

/* ---- Buttons & inputs ---- */
.stButton > button {
    border-radius: 8px !important;
    font-weight: 600 !important;
}
div[data-testid="stChatInput"], .stTextInput > div > div, .stTextArea textarea {
    border-radius: 10px !important;
}
hr, div[data-testid="stDivider"] { border-color: var(--border) !important; opacity: 0.6; }
</style>
"""


def inject_theme():
    st.markdown(CSS, unsafe_allow_html=True)


def priority_badge_html(priority: str) -> str:
    color = PRIORITY_COLORS.get(priority, "#8B90A0")
    return f'<span class="badge" style="background:{color}22;color:{color};">{priority}</span>'


def status_badge_html(status: str) -> str:
    color = STATUS_COLORS.get(status, "#8B90A0")
    return f'<span class="badge" style="background:{color}22;color:{color};">{status}</span>'
