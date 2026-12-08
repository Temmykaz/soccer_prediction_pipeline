"""
Modern Sports Analytics UI/UX Theme & Components for Streamlit.
Designed according to modern sports data intelligence standards (Opta, FotMob, FBref).
Provides responsive dark theme, glassmorphic cards, league badges, probability bars,
form badges, and dark Plotly templates.
High-contrast WCAG AAA compliant styling for BaseWeb inputs, popovers, and tables.
"""

from pathlib import Path
from typing import Dict, Any, List, Optional
from urllib.request import Request, urlopen
from io import BytesIO
from datetime import datetime, timezone
import json
import sys
import pandas as pd
import plotly.graph_objects as go


# ============================================================
# DESIGN TOKENS & COLOR PALETTES
# ============================================================

THEME = {
    "bg_dark": "#0a0e17",
    "bg_card": "#111827",
    "bg_card_secondary": "#1a2234",
    "bg_card_hover": "#1f293d",
    "border_subtle": "rgba(255, 255, 255, 0.08)",
    "border_accent": "rgba(56, 189, 248, 0.25)",

    # Sports outcome colors
    "color_home": "#10b981",       # Emerald
    "color_draw": "#f59e0b",       # Amber
    "color_away": "#f43f5e",       # Rose
    "color_cyan": "#06b6d4",       # Electric Cyan
    "color_blue": "#3b82f6",       # Primary Blue
    "color_purple": "#8b5cf6",     # Accent Violet

    # Text colors (WCAG AAA high contrast)
    "text_primary": "#f8fafc",
    "text_secondary": "#cbd5e1",
    "text_muted": "#94a3b8",
}

LEAGUE_CONFIG = {
    "Premier League": {
        "color": "#38003c",
        "accent": "#00ff85",
        "bg_badge": "rgba(56, 0, 60, 0.55)",
        "border": "#00ff85",
        "icon": "🦁",
        "short": "EPL"
    },
    "La Liga": {
        "color": "#ea580c",
        "accent": "#fdba74",
        "bg_badge": "rgba(234, 88, 12, 0.35)",
        "border": "#ea580c",
        "icon": "🇪🇸",
        "short": "LAL"
    },
    "Bundesliga": {
        "color": "#e11d48",
        "accent": "#fda4af",
        "bg_badge": "rgba(225, 29, 72, 0.35)",
        "border": "#e11d48",
        "icon": "🇩🇪",
        "short": "BUN"
    },
    "Serie A": {
        "color": "#0284c7",
        "accent": "#7dd3fc",
        "bg_badge": "rgba(2, 132, 199, 0.35)",
        "border": "#0284c7",
        "icon": "🇮🇹",
        "short": "SEA"
    },
    "Ligue 1": {
        "color": "#16a34a",
        "accent": "#86efac",
        "bg_badge": "rgba(22, 163, 74, 0.35)",
        "border": "#16a34a",
        "icon": "🇫🇷",
        "short": "L1"
    },
    "EPL": {
        "color": "#38003c",
        "accent": "#00ff85",
        "bg_badge": "rgba(56, 0, 60, 0.55)",
        "border": "#00ff85",
        "icon": "🦁",
        "short": "EPL"
    },
    "Champions League": {
        "color": "#1d4ed8",
        "accent": "#93c5fd",
        "bg_badge": "rgba(29, 78, 216, 0.4)",
        "border": "#3b82f6",
        "icon": "🏆",
        "short": "UCL"
    },
    "Europa League": {
        "color": "#d97706",
        "accent": "#fcd34d",
        "bg_badge": "rgba(217, 119, 6, 0.35)",
        "border": "#f59e0b",
        "icon": "🟠",
        "short": "UEL"
    },
    "Conference League": {
        "color": "#059669",
        "accent": "#6ee7b7",
        "bg_badge": "rgba(5, 150, 105, 0.35)",
        "border": "#10b981",
        "icon": "🟢",
        "short": "UECL"
    },
    "EFL Championship": {
        "color": "#4338ca",
        "accent": "#a5b4fc",
        "bg_badge": "rgba(67, 56, 202, 0.35)",
        "border": "#6366f1",
        "icon": "🏴󠁧󠁢󠁥󠁮󠁧󠁿",
        "short": "EFL"
    },
    "Eredivisie": {
        "color": "#dc2626",
        "accent": "#fca5a5",
        "bg_badge": "rgba(220, 38, 38, 0.35)",
        "border": "#ef4444",
        "icon": "🇳🇱",
        "short": "NED"
    },
    "Primeira Liga": {
        "color": "#15803d",
        "accent": "#86efac",
        "bg_badge": "rgba(21, 128, 61, 0.35)",
        "border": "#22c55e",
        "icon": "🇵🇹",
        "short": "POR"
    },
    "Belgian Pro League": {
        "color": "#ca8a04",
        "accent": "#fde047",
        "bg_badge": "rgba(202, 138, 4, 0.35)",
        "border": "#eab308",
        "icon": "🇧🇪",
        "short": "BEL"
    },
    "Super Lig": {
        "color": "#b91c1c",
        "accent": "#fca5a5",
        "bg_badge": "rgba(185, 28, 28, 0.35)",
        "border": "#ef4444",
        "icon": "🇹🇷",
        "short": "TUR"
    },
    "Scottish Premiership": {
        "color": "#1e40af",
        "accent": "#93c5fd",
        "bg_badge": "rgba(30, 64, 175, 0.35)",
        "border": "#3b82f6",
        "icon": "🏴󠁧󠁢󠁳󠁣󠁴󠁿",
        "short": "SCO"
    },
}

COMPETITION_GROUPS = {
    "UEFA European Cups": ["Champions League", "Europa League", "Conference League"],
    "Top 5 Leagues": ["Premier League", "La Liga", "Bundesliga", "Serie A", "Ligue 1"],
    "Other Major Leagues": [
        "EFL Championship",
        "Eredivisie",
        "Primeira Liga",
        "Belgian Pro League",
        "Super Lig",
        "Scottish Premiership",
    ],
}


# ============================================================
# MASTER CSS STYLESHEET (BULLETPROOF CONTRAST & DARK MODE)
# ============================================================

CUSTOM_CSS = """
<style>
/* Import Inter and Fira Code */
@import url('https://fonts.googleapis.com/css2?family=Fira+Code:wght@400;500;600;700&family=Inter:wght@300;400;500;600;700;800&display=swap');

/* Global Root Styling */
:root {
    --bg-main: #0a0e17;
    --card-bg: #111827;
    --card-border: rgba(255, 255, 255, 0.09);
    --accent-emerald: #10b981;
    --accent-cyan: #38bdf8;
    --accent-amber: #f59e0b;
    --accent-rose: #f43f5e;
}

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    color: #f1f5f9;
}

/* Base App Layout */
.stApp {
    background: radial-gradient(circle at 15% 15%, #131b2e 0%, #0a0e17 60%, #070a10 100%) !important;
    color: #f1f5f9 !important;
}

/* ============================================================
   UNIVERSAL TEXT CONTRAST (FIX INVISIBLE TEXT)
   ============================================================ */

/* All headings, paragraphs, and list items */
p, span, li, a {
    color: #e2e8f0;
}

/* Markdown container paragraphs */
div[data-testid="stMarkdownContainer"] p {
    color: #e2e8f0 !important;
    line-height: 1.5;
}

div[data-testid="stMarkdownContainer"] h1,
div[data-testid="stMarkdownContainer"] h2,
div[data-testid="stMarkdownContainer"] h3,
div[data-testid="stMarkdownContainer"] h4 {
    color: #f8fafc !important;
    font-weight: 700 !important;
    letter-spacing: -0.02em;
}

/* Captions - ensure high contrast (> 5.5:1 ratio) */
[data-testid="stCaptionContainer"] p,
[data-testid="stCaptionContainer"] span,
.stCaption {
    color: #94a3b8 !important;
    font-size: 0.82rem !important;
}

/* Widget Labels (Main and Sidebar) */
[data-testid="stWidgetLabel"] label,
[data-testid="stWidgetLabel"] p,
[data-testid="stWidgetLabel"] span {
    color: #cbd5e1 !important;
    font-weight: 600 !important;
    font-size: 0.85rem !important;
    letter-spacing: 0.02em;
}

/* ============================================================
   SIDEBAR STYLING
   ============================================================ */

section[data-testid="stSidebar"] {
    background-color: #0d121f !important;
    border-right: 1px solid rgba(255, 255, 255, 0.08) !important;
}

section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] label {
    color: #cbd5e1 !important;
}

section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
    color: #f8fafc !important;
}

/* ============================================================
   BASEWEB WIDGETS: SELECTBOX, INPUTS, POPOVERS, MENUS
   ============================================================ */

/* Selectbox & Multiselect Trigger Containers */
div[data-baseweb="select"] {
    background-color: #162032 !important;
    border: 1px solid rgba(255, 255, 255, 0.12) !important;
    border-radius: 8px !important;
}

div[data-baseweb="select"] > div {
    background-color: #162032 !important;
    color: #f8fafc !important;
}

div[data-baseweb="select"] span {
    color: #f8fafc !important;
}

div[data-baseweb="select"] svg {
    fill: #94a3b8 !important;
}

/* Dropdown Popover & Option List */
div[data-baseweb="popover"],
div[data-baseweb="popover"] > div,
ul[role="listbox"] {
    background-color: #111827 !important;
    border: 1px solid rgba(255, 255, 255, 0.15) !important;
    box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.7) !important;
    border-radius: 8px !important;
}

li[role="option"] {
    background-color: #111827 !important;
    color: #f8fafc !important;
    padding: 8px 12px !important;
}

li[role="option"]:hover,
li[aria-selected="true"] {
    background-color: #1e293b !important;
    color: #38bdf8 !important;
}

/* Text Inputs & Date Input */
div[data-baseweb="input"] {
    background-color: #162032 !important;
    border: 1px solid rgba(255, 255, 255, 0.12) !important;
    border-radius: 8px !important;
}

div[data-baseweb="input"] input {
    background-color: transparent !important;
    color: #f8fafc !important;
}

div[data-baseweb="input"] input::placeholder {
    color: #64748b !important;
}

/* Calendar Date Picker Popover */
div[data-baseweb="calendar"] {
    background-color: #111827 !important;
    color: #f8fafc !important;
}

div[data-baseweb="calendar"] * {
    color: #f8fafc !important;
}

/* Radio Buttons & Checkboxes */
div[role="radiogroup"] label {
    color: #cbd5e1 !important;
}

div[role="radiogroup"] label div[data-testid="stMarkdownContainer"] p {
    color: #cbd5e1 !important;
    font-size: 0.88rem !important;
}

label[data-baseweb="checkbox"] p {
    color: #cbd5e1 !important;
}

/* Expanders */
[data-testid="stExpander"] details {
    background-color: #111827 !important;
    border: 1px solid rgba(255, 255, 255, 0.08) !important;
    border-radius: 10px !important;
}

[data-testid="stExpander"] details summary {
    color: #f8fafc !important;
    font-weight: 600 !important;
}

[data-testid="stExpander"] details summary p {
    color: #f8fafc !important;
}

/* Streamlit Native Metrics */
[data-testid="stMetricLabel"] p {
    color: #94a3b8 !important;
    font-weight: 600 !important;
    font-size: 0.8rem !important;
    text-transform: uppercase !important;
    letter-spacing: 0.04em !important;
}

[data-testid="stMetricValue"] div {
    color: #f8fafc !important;
    font-family: 'Fira Code', monospace !important;
    font-weight: 800 !important;
}

/* Alert Boxes (Info, Warning, Error, Success) */
[data-testid="stAlert"] {
    background-color: rgba(17, 24, 39, 0.8) !important;
    border: 1px solid rgba(255, 255, 255, 0.1) !important;
    color: #f8fafc !important;
    border-radius: 10px !important;
}

[data-testid="stAlert"] p {
    color: #f8fafc !important;
}

/* Dataframe Container */
[data-testid="stDataFrame"] {
    border: 1px solid rgba(255, 255, 255, 0.1) !important;
    border-radius: 12px !important;
    overflow: hidden !important;
    background-color: #111827 !important;
}

/* ============================================================
   CUSTOM CARDS & COMPONENTS
   ============================================================ */

/* Hero Title Banner */
.hero-banner {
    background: linear-gradient(135deg, rgba(30, 41, 59, 0.85) 0%, rgba(15, 23, 42, 0.98) 100%);
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-radius: 16px;
    padding: 24px 30px;
    margin-bottom: 24px;
    backdrop-filter: blur(12px);
    box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.4), 0 0 20px rgba(56, 189, 248, 0.05);
}

.hero-title {
    font-size: clamp(1.4rem, 3.5vw, 2.2rem);
    font-weight: 800;
    letter-spacing: -0.03em;
    background: linear-gradient(90deg, #ffffff 0%, #38bdf8 50%, #34d399 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0;
    line-height: 1.2;
}

.hero-subtitle {
    color: #cbd5e1 !important;
    font-size: clamp(0.85rem, 1.8vw, 1.0rem);
    margin-top: 8px;
    font-weight: 400;
    line-height: 1.4;
}

/* Metric KPI Card */
.kpi-card {
    background: #111827;
    border: 1px solid rgba(255, 255, 255, 0.09);
    border-radius: 14px;
    padding: 16px 20px;
    transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
    box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.25);
    position: relative;
    overflow: hidden;
    min-width: 0;
}

.kpi-card:hover {
    transform: translateY(-2px);
    border-color: rgba(56, 189, 248, 0.35);
    box-shadow: 0 8px 16px -2px rgba(0, 0, 0, 0.4), 0 0 12px rgba(56, 189, 248, 0.15);
}

.kpi-label {
    font-size: 0.78rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #94a3b8;
    margin-bottom: 4px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

.kpi-value {
    font-size: clamp(1.3rem, 2.8vw, 1.85rem);
    font-weight: 800;
    font-family: 'Fira Code', monospace;
    color: #f8fafc;
    line-height: 1.15;
    word-break: break-word;
}

.kpi-caption {
    font-size: 0.8rem;
    color: #94a3b8;
    margin-top: 6px;
    font-weight: 500;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

/* Match Preview Card */
.match-card {
    background: #111827;
    border: 1px solid rgba(255, 255, 255, 0.09);
    border-radius: 14px;
    padding: 18px 22px;
    margin-bottom: 14px;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.25);
    transition: all 0.2s ease-in-out;
}

.match-card:hover {
    border-color: rgba(56, 189, 248, 0.35);
    box-shadow: 0 8px 20px rgba(0, 0, 0, 0.35);
    background: #141e33;
}

.match-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 1px solid rgba(255, 255, 255, 0.07);
    padding-bottom: 10px;
    margin-bottom: 14px;
    font-size: 0.82rem;
}

.match-date-badge {
    color: #cbd5e1;
    font-weight: 500;
}

.match-teams-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 14px;
    gap: 12px;
}

.team-block {
    flex: 1;
    min-width: 0;
}

.team-block.home {
    text-align: left;
}

.team-block.away {
    text-align: right;
}

.team-title {
    font-size: clamp(0.95rem, 2.2vw, 1.15rem);
    font-weight: 700;
    color: #ffffff;
    word-break: break-word;
    overflow: hidden;
    line-height: 1.25;
}

.team-xg {
    font-family: 'Fira Code', monospace;
    font-size: 0.85rem;
    color: #38bdf8;
    margin-top: 3px;
    font-weight: 600;
}

.vs-pill {
    background: rgba(255, 255, 255, 0.06);
    border: 1px solid rgba(255, 255, 255, 0.12);
    color: #94a3b8;
    font-size: 0.75rem;
    font-weight: 700;
    padding: 3px 8px;
    border-radius: 10px;
    flex-shrink: 0;
}

/* Modern Multi-Segment Probability Bar */
.prob-bar-wrapper {
    margin: 12px 0 8px 0;
}

.prob-bar-labels {
    display: flex;
    justify-content: space-between;
    font-size: 0.78rem;
    font-weight: 600;
    margin-bottom: 5px;
}

.prob-label-home { color: #10b981; }
.prob-label-draw { color: #fbbf24; }
.prob-label-away { color: #f43f5e; }

.prob-bar-container {
    display: flex;
    height: 10px;
    width: 100%;
    border-radius: 5px;
    overflow: hidden;
    background: rgba(255, 255, 255, 0.08);
}

.prob-segment-home {
    background: linear-gradient(90deg, #059669, #10b981);
    transition: width 0.4s ease;
}

.prob-segment-draw {
    background: linear-gradient(90deg, #d97706, #f59e0b);
    transition: width 0.4s ease;
}

.prob-segment-away {
    background: linear-gradient(90deg, #e11d48, #f43f5e);
    transition: width 0.4s ease;
}

/* Scoreline Chips */
.score-chips-row {
    display: flex;
    gap: 8px;
    align-items: center;
    flex-wrap: wrap;
    margin-top: 10px;
}

.score-chip {
    background: rgba(255, 255, 255, 0.05);
    border: 1px solid rgba(255, 255, 255, 0.1);
    border-radius: 6px;
    padding: 4px 10px;
    font-family: 'Fira Code', monospace;
    font-size: 0.82rem;
    color: #f1f5f9;
}

.score-chip.top {
    background: rgba(16, 185, 129, 0.18);
    border-color: rgba(16, 185, 129, 0.45);
    color: #34d399;
    font-weight: 700;
}

/* Form Pills (W/D/L) - High Contrast */
.form-pill {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 22px;
    height: 22px;
    border-radius: 50%;
    font-size: 0.72rem;
    font-weight: 800 !important;
    margin: 0 2px;
    color: #ffffff !important;
    text-shadow: 0 1px 2px rgba(0,0,0,0.4);
}

.form-pill-w { background-color: #10b981 !important; border: 1px solid #34d399; }
.form-pill-d { background-color: #f59e0b !important; border: 1px solid #fbbf24; }
.form-pill-l { background-color: #ef4444 !important; border: 1px solid #f87171; }

/* Streamlit Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    background-color: transparent;
    border-bottom: 1px solid rgba(255, 255, 255, 0.1);
    padding-bottom: 4px;
}

.stTabs [data-baseweb="tab"] {
    padding: 10px 20px;
    background-color: rgba(255, 255, 255, 0.03);
    border-radius: 8px 8px 0 0;
    border: 1px solid transparent;
    color: #94a3b8 !important;
    font-weight: 600;
    font-size: 0.92rem;
    transition: all 0.2s ease;
}

.stTabs [aria-selected="true"] {
    background-color: #111827 !important;
    color: #38bdf8 !important;
    border: 1px solid rgba(255, 255, 255, 0.15) !important;
    border-bottom-color: #111827 !important;
}

/* Streamlit Buttons */
.stButton>button {
    background: linear-gradient(135deg, #1e293b, #0f172a) !important;
    color: #f8fafc !important;
    border: 1px solid rgba(255, 255, 255, 0.15) !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    padding: 8px 18px !important;
    transition: all 0.2s ease;
}

.stButton>button:hover {
    border-color: #38bdf8 !important;
    color: #38bdf8 !important;
    box-shadow: 0 0 12px rgba(56, 189, 248, 0.25) !important;
}

.stDownloadButton>button {
    background: linear-gradient(135deg, #059669, #10b981) !important;
    color: #ffffff !important;
    font-weight: 700 !important;
    border: none !important;
    border-radius: 8px !important;
    box-shadow: 0 4px 12px rgba(16, 185, 129, 0.3) !important;
}

/* Match Inspector Deep Dive Card */
.match-inspector-card {
    background: linear-gradient(135deg, #111827 0%, #172033 100%);
    border: 1px solid rgba(255, 255, 255, 0.1);
    border-radius: 14px;
    padding: 22px;
    margin-bottom: 20px;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
}

.match-inspector-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 14px;
    flex-wrap: wrap;
    gap: 8px;
}

.inspector-teams-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    text-align: center;
    gap: 16px;
}

.inspector-team-home {
    flex: 1;
    text-align: left;
    min-width: 0;
}

.inspector-team-away {
    flex: 1;
    text-align: right;
    min-width: 0;
}

.inspector-team-title {
    font-size: clamp(1.15rem, 2.5vw, 1.65rem);
    font-weight: 800;
    color: #ffffff;
    line-height: 1.2;
    word-break: break-word;
}

.inspector-vs-block {
    padding: 0 16px;
    flex-shrink: 0;
}

.inspector-xg-score {
    font-size: clamp(1.3rem, 2.8vw, 1.85rem);
    font-weight: 900;
    color: #38bdf8;
    font-family: 'Fira Code', monospace;
}

/* Actual Results & Audit Badges */
.actual-result-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-top: 10px;
    padding-top: 10px;
    border-top: 1px dashed rgba(255, 255, 255, 0.1);
    gap: 8px;
    flex-wrap: wrap;
}

.actual-score-badge {
    background: rgba(255, 255, 255, 0.06);
    border: 1px solid rgba(255, 255, 255, 0.14);
    color: #f8fafc;
    font-family: 'Fira Code', monospace;
    font-size: 0.8rem;
    font-weight: 700;
    padding: 3px 10px;
    border-radius: 6px;
}

.hit-badge {
    background: rgba(16, 185, 129, 0.18);
    border: 1px solid rgba(16, 185, 129, 0.45);
    color: #34d399;
    font-size: 0.74rem;
    font-weight: 800;
    padding: 3px 10px;
    border-radius: 12px;
    letter-spacing: 0.03em;
}

.miss-badge {
    background: rgba(244, 63, 94, 0.16);
    border: 1px solid rgba(244, 63, 94, 0.42);
    color: #fb7185;
    font-size: 0.74rem;
    font-weight: 800;
    padding: 3px 10px;
    border-radius: 12px;
    letter-spacing: 0.03em;
}

.pending-badge {
    background: rgba(148, 163, 184, 0.1);
    border: 1px solid rgba(148, 163, 184, 0.22);
    color: #94a3b8;
    font-size: 0.72rem;
    font-weight: 600;
    padding: 2px 8px;
    border-radius: 12px;
}

/* Custom scrollbars */
::-webkit-scrollbar {
    width: 6px;
    height: 6px;
}
::-webkit-scrollbar-track {
    background: #0a0e17;
}
::-webkit-scrollbar-thumb {
    background: #1e293b;
    border-radius: 3px;
}
::-webkit-scrollbar-thumb:hover {
    background: #334155;
}

/* ============================================================
   RESPONSIVE DESIGN BREAKPOINTS
   ============================================================ */

/* Large Tablets & Small Laptops (<= 1100px) */
@media (max-width: 1100px) {
    .kpi-card {
        padding: 14px 16px;
    }
    .kpi-label {
        font-size: 0.72rem;
    }
}

/* Tablets (<= 880px): Wrap columns into 2-column grid */
@media (max-width: 880px) {
    div[data-testid="stHorizontalBlock"] {
        flex-wrap: wrap !important;
        gap: 12px 10px !important;
    }
    div[data-testid="stHorizontalBlock"] > div[data-testid="column"] {
        flex: 1 1 calc(50% - 10px) !important;
        min-width: calc(50% - 10px) !important;
    }
    .hero-banner {
        padding: 20px 22px;
        margin-bottom: 18px;
    }
    .match-card {
        padding: 16px 18px;
    }
    .stTabs [data-baseweb="tab-list"] {
        overflow-x: auto !important;
        white-space: nowrap !important;
        scrollbar-width: thin;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 8px 14px !important;
        font-size: 0.85rem !important;
    }
}

/* Mobile Screens (<= 640px): Full width cards, stacked inspector */
@media (max-width: 640px) {
    .main .block-container {
        padding-top: 1.2rem !important;
        padding-left: 0.75rem !important;
        padding-right: 0.75rem !important;
        padding-bottom: 2.5rem !important;
    }
    div[data-testid="stHorizontalBlock"] > div[data-testid="column"] {
        flex: 1 1 100% !important;
        min-width: 100% !important;
    }
    .hero-banner {
        padding: 16px !important;
        margin-bottom: 14px !important;
        border-radius: 12px !important;
    }
    .hero-title {
        font-size: 1.3rem !important;
    }
    .hero-subtitle {
        font-size: 0.82rem !important;
    }
    .match-card {
        padding: 14px !important;
        margin-bottom: 12px !important;
        border-radius: 12px !important;
    }
    .match-header {
        flex-direction: row !important;
        flex-wrap: wrap !important;
        gap: 6px !important;
        font-size: 0.78rem !important;
    }
    .match-teams-row {
        gap: 8px !important;
    }
    .vs-pill {
        font-size: 0.68rem !important;
        padding: 2px 6px !important;
    }
    .prob-bar-labels {
        font-size: 0.72rem !important;
    }
    .prob-bar-container {
        height: 8px !important;
    }
    .score-chips-row {
        gap: 5px !important;
    }
    .score-chip {
        font-size: 0.74rem !important;
        padding: 2px 7px !important;
    }
    .inspector-teams-row {
        flex-direction: column !important;
        gap: 12px !important;
    }
    .inspector-team-home,
    .inspector-team-away {
        text-align: center !important;
    }
    .inspector-vs-block {
        padding: 4px 0 !important;
    }
}

/* Extra-small mobile screens (<= 400px) */
@media (max-width: 400px) {
    .main .block-container {
        padding-left: 0.5rem !important;
        padding-right: 0.5rem !important;
    }
    .hero-title {
        font-size: 1.15rem !important;
    }
    .kpi-card {
        padding: 12px !important;
    }
    .kpi-value {
        font-size: 1.25rem !important;
    }
}
</style>
"""


# ============================================================
# HELPER FUNCTIONS FOR HTML RENDERING (CLEAN COMMONMARK SAFE)
# ============================================================

def clean_html(s: str) -> str:
    """
    Strip leading and trailing whitespace from every line of an HTML string.
    This guarantees that CommonMark/Streamlit will NEVER treat indented HTML
    as a Markdown <pre><code> block.
    """
    return "\n".join(line.strip() for line in s.strip().splitlines() if line.strip())


def get_league_badge_html(league_name: str) -> str:
    """Return stylized HTML badge with league icon and theme colors."""
    cfg = LEAGUE_CONFIG.get(league_name, {
        "color": "#475569",
        "accent": "#94a3b8",
        "bg_badge": "rgba(71, 85, 105, 0.35)",
        "border": "#64748b",
        "icon": "⚽",
        "short": league_name[:3].upper()
    })

    return clean_html(
        f'<span style="background: {cfg["bg_badge"]}; border: 1px solid {cfg["border"]}; '
        f'color: {cfg["accent"]}; padding: 3px 9px; border-radius: 12px; '
        f'font-size: 0.75rem; font-weight: 700; letter-spacing: 0.04em; display: inline-flex; align-items: center; gap: 5px;">'
        f'{cfg["icon"]} {league_name}</span>'
    )


def render_prob_bar(home_pct: float, draw_pct: float, away_pct: float) -> str:
    """Render a 3-segment stacked horizontal outcome probability bar."""
    h_w = max(0.0, min(100.0, home_pct))
    d_w = max(0.0, min(100.0, draw_pct))
    a_w = max(0.0, min(100.0, away_pct))

    total = h_w + d_w + a_w
    if total > 0:
        h_w = (h_w / total) * 100
        d_w = (d_w / total) * 100
        a_w = (a_w / total) * 100

    raw_html = f"""
    <div class="prob-bar-wrapper">
        <div class="prob-bar-labels">
            <span class="prob-label-home">Home {h_w:.1f}%</span>
            <span class="prob-label-draw">Draw {d_w:.1f}%</span>
            <span class="prob-label-away">Away {a_w:.1f}%</span>
        </div>
        <div class="prob-bar-container">
            <div class="prob-segment-home" style="width: {h_w:.2f}%;" title="Home: {h_w:.1f}%"></div>
            <div class="prob-segment-draw" style="width: {d_w:.2f}%;" title="Draw: {d_w:.1f}%"></div>
            <div class="prob-segment-away" style="width: {a_w:.2f}%;" title="Away: {a_w:.1f}%"></div>
        </div>
    </div>
    """
    return clean_html(raw_html)


def render_form_badges(form_df: Optional[pd.DataFrame]) -> str:
    """Render 5-match form pills W/D/L with high contrast."""
    if form_df is None or form_df.empty:
        return '<span style="color: #94a3b8; font-size: 0.75rem;">No recent matches</span>'

    pills = []
    for _, row in form_df.head(5).iterrows():
        res = str(row.get("Result", "")).upper()
        if res == "W":
            cls = "form-pill-w"
        elif res == "D":
            cls = "form-pill-d"
        else:
            cls = "form-pill-l"
        opp = row.get("Opponent", "")
        score = row.get("Score", "")
        date = row.get("Date", "")
        pills.append(f'<span class="form-pill {cls}" title="{date}: vs {opp} ({score})">{res}</span>')

    return "".join(pills)


def get_plotly_dark_layout(title: str = "", height: int = 400) -> Dict[str, Any]:
    """Get standardized modern dark-mode Plotly layout."""
    layout = {
        "title": {
            "text": title,
            "font": {"family": "Inter, sans-serif", "size": 15, "color": "#f8fafc"},
            "x": 0.02,
            "xanchor": "left"
        },
        "height": height,
        "autosize": True,
        "paper_bgcolor": "rgba(17, 24, 39, 0)",
        "plot_bgcolor": "rgba(17, 24, 39, 0)",
        "font": {"family": "Inter, sans-serif", "color": "#cbd5e1", "size": 12},
        "margin": {"l": 40, "r": 20, "t": 45, "b": 40},
        "xaxis": {
            "gridcolor": "rgba(255, 255, 255, 0.08)",
            "zerolinecolor": "rgba(255, 255, 255, 0.12)",
            "tickfont": {"size": 11, "color": "#cbd5e1"}
        },
        "yaxis": {
            "gridcolor": "rgba(255, 255, 255, 0.08)",
            "zerolinecolor": "rgba(255, 255, 255, 0.12)",
            "tickfont": {"size": 11, "color": "#cbd5e1"}
        },
        "legend": {
            "font": {"color": "#f8fafc", "size": 11},
            "bgcolor": "rgba(17, 24, 39, 0.85)",
            "bordercolor": "rgba(255, 255, 255, 0.12)",
            "borderwidth": 1
        },
        "hoverlabel": {
            "bgcolor": "#1e293b",
            "bordercolor": "rgba(255, 255, 255, 0.2)",
            "font": {"family": "Inter, sans-serif", "color": "#f8fafc", "size": 12}
        }
    }
    return layout


# ============================================================
# ACTUAL RESULTS MATCHING & TEST EVALUATION HELPERS
# ============================================================

def merge_actual_results(pred_df: pd.DataFrame, actual_df: pd.DataFrame) -> pd.DataFrame:
    """
    Join predicted fixtures against actual_results.csv on (match_date, home_team, away_team).
    Adds: actual_home_goals, actual_away_goals, actual_result, predicted_outcome,
          actual_score_str, and is_correct (True/False/None).
    """
    out = pred_df.copy()
    if out.empty:
        return out

    # Derive predicted_outcome if missing
    if "predicted_outcome" not in out.columns and {
        "home_probability", "draw_probability", "away_probability"
    }.issubset(out.columns):
        probs = out[["home_probability", "draw_probability", "away_probability"]].values
        labels = ["H", "D", "A"]
        out["predicted_outcome"] = [labels[int(i)] for i in probs.argmax(axis=1)]

    if actual_df is None or actual_df.empty:
        out["actual_home_goals"] = pd.NA
        out["actual_away_goals"] = pd.NA
        out["actual_result"] = pd.NA
        out["actual_score_str"] = None
        out["is_correct"] = None
        out["is_exact_score"] = None
        return out

    act = actual_df.copy()
    out["_join_date"] = pd.to_datetime(out["match_date"], errors="coerce").dt.strftime("%Y-%m-%d")
    act["_join_date"] = pd.to_datetime(act["match_date"], errors="coerce").dt.strftime("%Y-%m-%d")
    out["_join_home"] = out["home_team"].astype(str).str.strip().str.lower()
    out["_join_away"] = out["away_team"].astype(str).str.strip().str.lower()
    act["_join_home"] = act["home_team"].astype(str).str.strip().str.lower()
    act["_join_away"] = act["away_team"].astype(str).str.strip().str.lower()

    act_dedup = act[["_join_date", "_join_home", "_join_away", "actual_home_goals", "actual_away_goals", "actual_result"]].drop_duplicates(
        subset=["_join_date", "_join_home", "_join_away"], keep="last"
    )

    merged = out.merge(act_dedup, on=["_join_date", "_join_home", "_join_away"], how="left")
    merged.drop(columns=["_join_date", "_join_home", "_join_away"], inplace=True, errors="ignore")

    def _score_str(r):
        if pd.notna(r.get("actual_home_goals")) and pd.notna(r.get("actual_away_goals")):
            return f"{int(r['actual_home_goals'])} - {int(r['actual_away_goals'])}"
        return None

    def _is_correct(r):
        if pd.notna(r.get("actual_result")) and pd.notna(r.get("predicted_outcome")):
            return str(r["actual_result"]).strip().upper() == str(r["predicted_outcome"]).strip().upper()
        return None

    def _is_exact(r):
        if pd.notna(r.get("actual_home_goals")) and pd.notna(r.get("actual_away_goals")) and pd.notna(r.get("most_likely_score")):
            actual_compact = f"{int(r['actual_home_goals'])}-{int(r['actual_away_goals'])}"
            return actual_compact == str(r["most_likely_score"]).strip().replace(" ", "")
        return None

    merged["actual_score_str"] = merged.apply(_score_str, axis=1)
    merged["is_correct"] = merged.apply(_is_correct, axis=1)
    merged["is_exact_score"] = merged.apply(_is_exact, axis=1)
    return merged


def render_actual_result_badge(row: pd.Series) -> str:
    """Render an HTML row showing Actual Score, 1X2 Hit/Miss (with Pick), and Exact Score status."""
    score_str = row.get("actual_score_str")
    if not score_str:
        return ""

    act_res = str(row.get("actual_result", "")).strip().upper()
    pred_pick = str(row.get("predicted_outcome", "")).strip().upper()
    pick_label = f" (Pick: {pred_pick})" if pred_pick else ""
    is_corr = row.get("is_correct")
    is_exact = row.get("is_exact_score")

    badges = []
    if is_exact is True:
        badges.append('<span class="hit-badge">🎯 Exact Score</span>')
    if is_corr is True:
        badges.append(f'<span class="hit-badge">✓ 1X2 Hit{pick_label}</span>')
    elif is_corr is False:
        badges.append(f'<span class="miss-badge">✗ 1X2 Miss{pick_label}</span>')

    status_html = " ".join(badges)
    return clean_html(f"""
    <div class="actual-result-row">
        <span class="actual-score-badge">Actual FT: {score_str} ({act_res})</span>
        <div style="display: flex; gap: 6px; flex-wrap: wrap;">{status_html}</div>
    </div>
    """)


def load_test_predictions_all_leagues(root: Path) -> pd.DataFrame:
    """
    Load out-of-sample test_predictions.csv across all 5 leagues from
    models/goal_prediction/test_evaluation/{league}/test_predictions.csv.
    """
    eval_dir = root / "models" / "goal_prediction" / "test_evaluation"
    league_map = {
        "epl": "Premier League",
        "laliga": "La Liga",
        "bundesliga": "Bundesliga",
        "serie_a": "Serie A",
        "ligue_1": "Ligue 1",
        "championship": "EFL Championship",
        "eredivisie": "Eredivisie",
        "primeira_liga": "Primeira Liga",
        "pro_league": "Belgian Pro League",
        "super_lig": "Super Lig",
        "scottish_premiership": "Scottish Premiership",
    }
    frames = []
    for folder, display_name in league_map.items():
        path = eval_dir / folder / "test_predictions.csv"
        if path.exists():
            try:
                df = pd.read_csv(path)
                df["league_display"] = display_name
                frames.append(df)
            except Exception:
                continue

    if not frames:
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True)
    combined["match_date"] = pd.to_datetime(combined["match_date"], errors="coerce")
    combined["actual_home_goals"] = pd.to_numeric(combined["full_time_home_goals"], errors="coerce")
    combined["actual_away_goals"] = pd.to_numeric(combined["full_time_away_goals"], errors="coerce")

    # Prefer poisson_regression_predicted_* if present, fallback to predicted_*
    h_col = "poisson_regression_predicted_home_goals" if "poisson_regression_predicted_home_goals" in combined.columns else "predicted_home_goals"
    a_col = "poisson_regression_predicted_away_goals" if "poisson_regression_predicted_away_goals" in combined.columns else "predicted_away_goals"
    combined["pred_home_xg"] = pd.to_numeric(combined[h_col], errors="coerce")
    combined["pred_away_xg"] = pd.to_numeric(combined[a_col], errors="coerce")

    def _outcome(h, a):
        if pd.isna(h) or pd.isna(a):
            return None
        if h > a:
            return "H"
        if h < a:
            return "A"
        return "D"

    def _pred_lean(hx, ax):
        if pd.isna(hx) or pd.isna(ax):
            return None
        diff = hx - ax
        if diff > 0.25:
            return "H"
        if diff < -0.25:
            return "A"
        return "D"

    combined["actual_result"] = [_outcome(h, a) for h, a in zip(combined["actual_home_goals"], combined["actual_away_goals"])]
    combined["predicted_lean"] = [_pred_lean(h, a) for h, a in zip(combined["pred_home_xg"], combined["pred_away_xg"])]
    combined["is_correct"] = combined["actual_result"] == combined["predicted_lean"]
    combined["total_goal_error"] = (
        (combined["pred_home_xg"] + combined["pred_away_xg"])
        - (combined["actual_home_goals"] + combined["actual_away_goals"])
    ).abs()
    return combined.sort_values("match_date", ascending=False).reset_index(drop=True)


def sync_live_actual_results(root: Path) -> Dict[str, Any]:
    """
    Download latest 2026/27 completed match results from open-matchday for all 5 leagues,
    normalize team names using the project's canonical aliases, and merge them into
    data/goal_prediction/history/actual_results.csv.
    """
    base_url = "https://raw.githubusercontent.com/oladeeayo/open-matchday/master/data"
    league_sources = [
        ("epl", "Premier League", "ENG_1_premier-league"),
        ("laliga", "La Liga", "ESP_1_la-liga"),
        ("bundesliga", "Bundesliga", "GER_1_bundesliga"),
        ("serie_a", "Serie A", "ITA_1_serie-a"),
        ("ligue_1", "Ligue 1", "FRA_1_ligue-1"),
        ("champions_league", "Champions League", "UEFA_1_champions-league"),
        ("europa_league", "Europa League", "UEFA_1_europa-league"),
        ("conference_league", "Conference League", "UEFA_1_conference-league"),
        ("championship", "EFL Championship", "ENG_2_championship"),
        ("eredivisie", "Eredivisie", "NED_1_eredivisie"),
        ("primeira_liga", "Primeira Liga", "POR_1_primeira-liga"),
        ("pro_league", "Belgian Pro League", "BEL_1_pro-league"),
        ("super_lig", "Super Lig", "TUR_1_super-lig"),
        ("scottish_premiership", "Scottish Premiership", "SCO_1_premiership"),
    ]

    # Load existing normalizers from scripts/
    scripts_dir = root / "scripts"
    leagues_scripts = scripts_dir / "leagues"
    for p in (str(scripts_dir), str(leagues_scripts)):
        if p not in sys.path:
            sys.path.insert(0, p)

    epl_normalize = None
    team_aliases: Dict[str, Dict[str, str]] = {}
    try:
        import generate_upcoming_predictions as gup
        epl_normalize = getattr(gup, "normalize_team", None)
    except Exception:
        pass
    try:
        import normalize_team_names as ntn
        team_aliases = getattr(ntn, "TEAM_ALIASES", {})
    except Exception:
        pass

    new_frames = []
    downloaded_count = 0
    errors = []

    for slug, display_name, folder in league_sources:
        url = f"{base_url}/{folder}/results_2627.csv"
        try:
            req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urlopen(req, timeout=20) as resp:
                raw = pd.read_csv(BytesIO(resp.read()))
            if raw.empty:
                continue

            df = pd.DataFrame()
            df["league"] = [display_name] * len(raw)
            df["match_date"] = pd.to_datetime(raw["date"], errors="coerce").dt.strftime("%Y-%m-%d")

            if slug == "epl" and callable(epl_normalize):
                df["home_team"] = raw["home"].astype(str).map(epl_normalize)
                df["away_team"] = raw["away"].astype(str).map(epl_normalize)
            else:
                alias_map = team_aliases.get(slug, {})
                df["home_team"] = raw["home"].astype(str).str.strip().replace(alias_map)
                df["away_team"] = raw["away"].astype(str).str.strip().replace(alias_map)

            df["actual_home_goals"] = pd.to_numeric(raw["ft_home"], errors="coerce")
            df["actual_away_goals"] = pd.to_numeric(raw["ft_away"], errors="coerce")
            df["actual_result"] = raw["ft_result"].astype(str).str.strip().str.upper()

            df = df.dropna(subset=["match_date", "home_team", "away_team", "actual_home_goals", "actual_away_goals"])
            df["actual_home_goals"] = df["actual_home_goals"].astype(int)
            df["actual_away_goals"] = df["actual_away_goals"].astype(int)
            df["fixture_key"] = [
                str((display_name.lower(), d, h.lower(), a.lower()))
                for d, h, a in zip(df["match_date"], df["home_team"], df["away_team"])
            ]
            downloaded_count += len(df)
            new_frames.append(df)
        except Exception as exc:
            errors.append(f"{display_name}: {exc}")

    actual_path = root / "data" / "goal_prediction" / "history" / "actual_results.csv"
    actual_path.parent.mkdir(parents=True, exist_ok=True)
    existing = pd.read_csv(actual_path) if actual_path.exists() else pd.DataFrame()
    before_count = len(existing)

    if new_frames:
        incoming = pd.concat(new_frames, ignore_index=True)
        combined = pd.concat([existing, incoming], ignore_index=True) if not existing.empty else incoming
        combined["match_date"] = pd.to_datetime(combined["match_date"], errors="coerce").dt.strftime("%Y-%m-%d")
        combined = combined.drop_duplicates(
            subset=["league", "match_date", "home_team", "away_team"], keep="last"
        ).sort_values(["match_date", "league", "home_team"]).reset_index(drop=True)

        tmp = actual_path.with_name(actual_path.name + ".tmp")
        combined.to_csv(tmp, index=False)
        tmp.replace(actual_path)
    else:
        combined = existing

    after_count = len(combined)
    latest_date = str(combined["match_date"].max()) if not combined.empty else "N/A"

    # Record sync timestamp so auto-sync knows data is fresh
    marker_path = actual_path.parent / ".last_actual_sync.json"
    try:
        marker_path.write_text(
            json.dumps({
                "synced_at_utc": datetime.now(timezone.utc).isoformat(),
                "total_rows": after_count,
                "latest_date": latest_date,
            }),
            encoding="utf-8",
        )
    except Exception:
        pass

    return {
        "downloaded_rows": downloaded_count,
        "added_rows": max(0, after_count - before_count),
        "total_rows": after_count,
        "latest_date": latest_date,
        "errors": errors,
    }


def auto_sync_actual_results_if_stale(root: Path, max_age_minutes: int = 30) -> Optional[Dict[str, Any]]:
    """
    Automatically sync live match results in the background if the last sync
    is older than `max_age_minutes` (or has never run). Fails gracefully if offline.
    """
    marker_path = root / "data" / "goal_prediction" / "history" / ".last_actual_sync.json"
    should_sync = True
    if marker_path.exists():
        try:
            meta = json.loads(marker_path.read_text(encoding="utf-8"))
            last_dt = datetime.fromisoformat(meta["synced_at_utc"])
            age_minutes = (datetime.now(timezone.utc) - last_dt).total_seconds() / 60.0
            if age_minutes < max_age_minutes:
                should_sync = False
        except Exception:
            should_sync = True

    if not should_sync:
        return None

    try:
        return sync_live_actual_results(root)
    except Exception:
        return None


def render_sync_sidebar_widget(root: Path) -> None:
    """
    Render a sidebar button that ALWAYS forces an immediate live match result sync
    regardless of the 30-minute auto-sync cooldown, and displays post-rerun feedback.
    """
    import streamlit as st

    if st.sidebar.button("🔄 Sync Live Match Results", width="stretch", key="force_sync_results_btn"):
        with st.spinner("Downloading latest 2026/27 match results..."):
            sync_res = sync_live_actual_results(root)
        if sync_res.get("errors"):
            st.session_state["sync_feedback"] = (
                "warning",
                f"Partial sync ({sync_res['downloaded_rows']} rows, latest: {sync_res['latest_date']}): {sync_res['errors'][0]}",
            )
        else:
            st.session_state["sync_feedback"] = (
                "success",
                f"Synced {sync_res['downloaded_rows']} results (+{sync_res['added_rows']} new, latest: {sync_res['latest_date']})",
            )
        st.cache_data.clear()
        st.rerun()

    feedback = st.session_state.pop("sync_feedback", None)
    if feedback:
        level, msg = feedback
        if level == "warning":
            st.sidebar.warning(msg)
        else:
            st.sidebar.success(msg)

    marker_path = root / "data" / "goal_prediction" / "history" / ".last_actual_sync.json"
    if marker_path.exists():
        try:
            meta = json.loads(marker_path.read_text(encoding="utf-8"))
            st.sidebar.caption(f"Results thru: `{meta.get('latest_date', 'N/A')}`")
        except Exception:
            pass
