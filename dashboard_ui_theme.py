"""
Modern Sports Analytics UI/UX Theme & Components for Streamlit.
Designed according to modern sports data intelligence standards (Opta, FotMob, FBref).
Provides responsive dark theme, glassmorphic cards, league badges, probability bars,
form badges, and dark Plotly templates.
High-contrast WCAG AAA compliant styling for BaseWeb inputs, popovers, and tables.
"""

from typing import Dict, Any, List, Optional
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
    }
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
    font-size: 2.2rem;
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
    font-size: 1.0rem;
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
}

.kpi-value {
    font-size: 1.85rem;
    font-weight: 800;
    font-family: 'Fira Code', monospace;
    color: #f8fafc;
    line-height: 1.1;
}

.kpi-caption {
    font-size: 0.8rem;
    color: #94a3b8;
    margin-top: 6px;
    font-weight: 500;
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
    font-size: 1.1rem;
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
