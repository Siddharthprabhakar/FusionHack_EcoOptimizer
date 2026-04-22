import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from model import (
    load_and_train, predict_output, predict_with_uncertainty,
    optimize_vacuum_with_band, feature_importance, FEATURES,
)
from insights import (
    sensitivity_analysis, tornado_data, historical_percentile,
    find_similar_conditions, operating_envelope,
    co2_equivalent, homes_powered, revenue_impact, ood_score,
)

# ─────────────────────────────────────────────────────────────────────────────
# Page setup
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="EcoOptimizer — Predictive Energy Optimization",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Design tokens
# ─────────────────────────────────────────────────────────────────────────────
PALETTE = {
    # Surfaces
    "bg":             "#0A0A0B",
    "bg_sidebar":     "#08080A",
    "surface":        "#111114",
    "surface_raised": "#17171B",
    "surface_hover":  "#1E1E23",
    # Borders
    "border":         "#1F1F24",
    "border_strong":  "#2A2A31",
    # Text
    "ink":            "#FAFAFA",
    "ink_secondary":  "#C7C7CC",
    "ink_muted":      "#8E8E93",
    "ink_subtle":     "#5C5C63",
    # Accent — refined emerald
    "accent":         "#10B981",
    "accent_bright":  "#34D399",
    "accent_dim":     "#064E3B",
    "accent_glow":    "rgba(52, 211, 153, 0.12)",
    # Warning
    "warn":           "#F5A524",
    "warn_dim":       "#422006",
    "warn_glow":      "rgba(245, 165, 36, 0.10)",
    # Grid
    "grid":           "#1A1A1E",
    "grid_strong":    "#26262B",
}

# Custom dark-compatible heatmap scale (bg → deep green → mint)
HEATMAP_SCALE = [
    [0.00, "#0A0A0B"],
    [0.20, "#0F2C22"],
    [0.45, "#064E3B"],
    [0.70, "#10B981"],
    [1.00, "#A7F3D0"],
]

# ─────────────────────────────────────────────────────────────────────────────
# Global CSS
# ─────────────────────────────────────────────────────────────────────────────
def inject_css():
    st.markdown(f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

    /* ─── Base ─── */
    html, body, .stApp {{
        background: {PALETTE['bg']} !important;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        color: {PALETTE['ink']} !important;
        -webkit-font-smoothing: antialiased;
        -moz-osx-font-smoothing: grayscale;
        letter-spacing: -0.011em;
    }}
    #MainMenu, footer, header[data-testid="stHeader"] {{ display: none !important; }}

    [data-testid="stSidebarHeader"] {{
        display: none !important;
    }}

    .block-container {{
        padding: 2.5rem 3rem 5rem 3rem !important;
        max-width: 1440px;
    }}

    /* Subtle ambient glow behind hero — restrained, not flashy */
    .stApp::before {{
        content: '';
        position: fixed;
        top: -240px; left: 50%;
        transform: translateX(-50%);
        width: 1000px; height: 620px;
        background: radial-gradient(ellipse at center, {PALETTE['accent_glow']} 0%, transparent 62%);
        pointer-events: none;
        z-index: 0;
    }}
    .main .block-container {{ position: relative; z-index: 1; }}

    /* ─── Sidebar ─── */
    section[data-testid="stSidebarHeader"] {{
    display: none !important;
    }}
    section[data-testid="stSidebar"] {{
        background: {PALETTE['bg_sidebar']} !important;
        border-right: 1px solid {PALETTE['border']};
    }}
    section[data-testid="stSidebar"] > div {{ padding-top: 1.25rem; }}
    section[data-testid="stSidebar"] * {{
        font-family: 'Inter', sans-serif;
        color: {PALETTE['ink']} !important;
    }}

    /* ─── Typography ─── */
    h1 {{
        font-size: 2.75rem !important;
        font-weight: 600 !important;
        letter-spacing: -0.045em !important;
        line-height: 1.05 !important;
        color: {PALETTE['ink']} !important;
        margin: 0 0 0.75rem 0 !important;
    }}
    h2 {{
        font-size: 1.625rem !important;
        font-weight: 600 !important;
        letter-spacing: -0.025em !important;
        color: {PALETTE['ink']} !important;
    }}
    h3 {{
        font-size: 1.125rem !important;
        font-weight: 600 !important;
        letter-spacing: -0.015em !important;
        color: {PALETTE['ink']} !important;
    }}
    p, span, div, label {{ color: {PALETTE['ink_secondary']}; }}

    /* ─── Hero ─── */
    .hero {{
        padding: 0.5rem 0 2rem 0;
        border-bottom: 1px solid {PALETTE['border']};
        margin-bottom: 2.25rem;
    }}
    .hero-badge {{
        display: inline-flex;
        align-items: center;
        gap: 8px;
        background: {PALETTE['surface']};
        border: 1px solid {PALETTE['border']};
        padding: 6px 14px 6px 10px;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 500;
        color: {PALETTE['ink_secondary']};
        letter-spacing: 0.005em;
        margin-bottom: 1.5rem;
    }}
    .hero-badge .dot {{
        width: 6px; height: 6px;
        border-radius: 50%;
        background: {PALETTE['accent_bright']};
        box-shadow: 0 0 10px {PALETTE['accent_bright']};
        animation: pulse 2.4s ease-in-out infinite;
    }}
    @keyframes pulse {{
        0%, 100% {{ opacity: 1; transform: scale(1); }}
        50%      {{ opacity: 0.55; transform: scale(0.92); }}
    }}
    .hero-title {{
        font-size: 3rem !important;
        font-weight: 600 !important;
        letter-spacing: -0.05em !important;
        line-height: 1.0 !important;
        background: linear-gradient(180deg, #FAFAFA 0%, #8E8E93 160%);
        -webkit-background-clip: text;
        background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0 0 1rem 0 !important;
    }}
    .hero-sub {{
        font-size: 1.0625rem;
        line-height: 1.5;
        color: {PALETTE['ink_muted']};
        max-width: 680px;
        margin: 0 0 1.75rem 0;
    }}
    .hero-status {{
        display: flex;
        gap: 2.5rem;
        flex-wrap: wrap;
        align-items: center;
    }}
    .hero-status .item {{ display: flex; flex-direction: column; gap: 3px; }}
    .hero-status .label {{
        font-size: 0.6875rem;
        font-weight: 500;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: {PALETTE['ink_subtle']};
    }}
    .hero-status .value {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.9375rem;
        font-weight: 500;
        color: {PALETTE['ink']};
        letter-spacing: -0.02em;
    }}
    .hero-status .value .live-dot {{
        display: inline-block;
        width: 7px; height: 7px;
        border-radius: 50%;
        background: {PALETTE['accent_bright']};
        box-shadow: 0 0 8px {PALETTE['accent_bright']};
        margin-right: 6px;
        vertical-align: middle;
    }}

    /* ─── Metric cards ─── */
    [data-testid="stMetric"] {{
        background: linear-gradient(180deg, {PALETTE['surface_raised']} 0%, {PALETTE['surface']} 100%);
        border: 1px solid {PALETTE['border']};
        border-radius: 14px;
        padding: 1.5rem 1.625rem 1.375rem 1.625rem;
        transition: all 0.2s ease;
        position: relative;
        overflow: hidden;
    }}
    [data-testid="stMetric"]::before {{
        content: '';
        position: absolute;
        top: 0; left: 0; right: 0;
        height: 1px;
        background: linear-gradient(90deg, transparent 0%, {PALETTE['border_strong']} 50%, transparent 100%);
    }}
    [data-testid="stMetric"]:hover {{
        border-color: {PALETTE['border_strong']};
        background: linear-gradient(180deg, {PALETTE['surface_hover']} 0%, {PALETTE['surface_raised']} 100%);
    }}
    [data-testid="stMetricLabel"],
    [data-testid="stMetricLabel"] > div {{
        color: {PALETTE['ink_muted']} !important;
        font-size: 0.7rem !important;
        text-transform: uppercase;
        letter-spacing: 0.11em;
        font-weight: 500 !important;
    }}
    [data-testid="stMetricValue"] {{
        font-family: 'JetBrains Mono', monospace !important;
        font-size: 2.125rem !important;
        font-weight: 500 !important;
        color: {PALETTE['ink']} !important;
        letter-spacing: -0.04em !important;
        line-height: 1.1 !important;
        margin-top: 0.5rem !important;
    }}
    [data-testid="stMetricDelta"] {{
        color: {PALETTE['accent_bright']} !important;
        font-weight: 500 !important;
        font-size: 0.8125rem !important;
        font-family: 'JetBrains Mono', monospace !important;
    }}
    [data-testid="stMetricDelta"] svg {{ fill: {PALETTE['accent_bright']} !important; }}

    /* ─── Tabs ─── */
    [data-baseweb="tab-list"] {{
        gap: 0;
        border-bottom: 1px solid {PALETTE['border']};
        background: transparent !important;
        padding: 0;
        margin-bottom: 2rem !important;
    }}
    [data-baseweb="tab"] {{
        background: transparent !important;
        padding: 14px 22px !important;
        font-weight: 500 !important;
        font-size: 0.9375rem !important;
        color: {PALETTE['ink_muted']} !important;
        border-bottom: 2px solid transparent !important;
        margin-bottom: -1px !important;
        transition: all 0.15s ease;
    }}
    [data-baseweb="tab"]:hover {{ color: {PALETTE['ink_secondary']} !important; }}
    [aria-selected="true"] {{
        color: {PALETTE['ink']} !important;
        border-bottom: 2px solid {PALETTE['accent']} !important;
    }}

    /* ─── Sliders ─── */
    .stSlider [data-baseweb="slider"] [role="slider"] {{
        background: {PALETTE['ink']} !important;
        border: 2px solid {PALETTE['accent']} !important;
        box-shadow: 0 0 0 4px rgba(16, 185, 129, 0.08);
        height: 16px !important; width: 16px !important;
    }}
    .stSlider [data-baseweb="slider"] > div > div > div {{
        background: {PALETTE['accent']} !important;
    }}
    .stSlider [data-testid="stTickBarMin"],
    .stSlider [data-testid="stTickBarMax"] {{
        color: {PALETTE['ink_subtle']} !important;
        font-family: 'JetBrains Mono', monospace !important;
        font-size: 0.7rem !important;
    }}
    .stSlider label {{
        color: {PALETTE['ink_secondary']} !important;
        font-size: 0.8125rem !important;
        font-weight: 500 !important;
    }}
    .stSlider [data-testid="stSliderTickBarValue"],
    .stSlider [role="slider"] + div {{
        color: {PALETTE['ink']} !important;
        font-family: 'JetBrains Mono', monospace !important;
        font-weight: 500 !important;
    }}

    /* ─── Text input ─── */
    .stTextInput label {{
        font-size: 0.7rem !important;
        font-weight: 500 !important;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        color: {PALETTE['ink_muted']} !important;
    }}
    .stTextInput input {{
        background: {PALETTE['surface']} !important;
        color: {PALETTE['ink']} !important;
        border: 1px solid {PALETTE['border']} !important;
        border-radius: 10px !important;
        font-family: 'JetBrains Mono', monospace !important;
        font-size: 0.8125rem !important;
        padding: 0.55rem 0.75rem !important;
        transition: all 0.15s ease;
    }}
    .stTextInput input:focus {{
        border-color: {PALETTE['accent']} !important;
        box-shadow: 0 0 0 3px {PALETTE['accent_glow']} !important;
        outline: none !important;
    }}

    /* ─── Sidebar custom blocks ─── */
    .sb-brand {{
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 0.25rem 0 1.5rem 0;
    }}
    .sb-brand-mark {{
        width: 30px; height: 30px;
        border-radius: 8px;
        background: linear-gradient(135deg, {PALETTE['accent']}, {PALETTE['accent_dim']});
        display: flex; align-items: center; justify-content: center;
        color: white; font-weight: 700; font-size: 0.95rem;
        box-shadow: 0 0 24px {PALETTE['accent_glow']},
                    inset 0 1px 0 rgba(255,255,255,0.15);
    }}
    .sb-brand-text {{
        font-size: 0.9375rem;
        font-weight: 600;
        letter-spacing: -0.015em;
        color: {PALETTE['ink']} !important;
    }}
    .sb-label {{
        font-size: 0.68rem;
        font-weight: 600;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: {PALETTE['ink_muted']} !important;
        margin: 1.5rem 0 0.75rem 0;
        padding-bottom: 0.5rem;
        border-bottom: 1px solid {PALETTE['border']};
    }}
    .sb-caption {{
        font-size: 0.75rem;
        color: {PALETTE['ink_muted']} !important;
        line-height: 1.55;
        padding: 0.75rem 0 0 0;
    }}
    .sb-metric-grid {{
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 8px;
        padding: 0.25rem 0;
    }}
    .sb-metric {{
        background: {PALETTE['surface']};
        border: 1px solid {PALETTE['border']};
        border-radius: 9px;
        padding: 10px 12px;
    }}
    .sb-metric .l {{
        font-size: 0.62rem;
        font-weight: 500;
        letter-spacing: 0.11em;
        text-transform: uppercase;
        color: {PALETTE['ink_subtle']} !important;
    }}
    .sb-metric .v {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.95rem;
        font-weight: 500;
        color: {PALETTE['ink']} !important;
        margin-top: 3px;
        letter-spacing: -0.02em;
    }}

    /* ─── Recommendation panel ─── */
    .eco-rec {{
        background: linear-gradient(135deg, rgba(16,185,129,0.045) 0%, rgba(16,185,129,0.008) 100%);
        border: 1px solid {PALETTE['border']};
        border-radius: 14px;
        padding: 1.5rem 1.75rem;
        position: relative;
        overflow: hidden;
    }}
    .eco-rec::before {{
        content: '';
        position: absolute;
        left: 0; top: 12%; bottom: 12%;
        width: 2px;
        background: linear-gradient(180deg, {PALETTE['accent_bright']} 0%, transparent 100%);
    }}
    .eco-rec-header {{
        display: flex;
        align-items: center;
        gap: 10px;
        margin-bottom: 0.75rem;
    }}
    .eco-rec-dot {{
        width: 8px; height: 8px;
        border-radius: 50%;
        background: {PALETTE['accent_bright']};
        box-shadow: 0 0 12px {PALETTE['accent_bright']};
        animation: pulse 2.4s ease-in-out infinite;
    }}
    .eco-rec-title {{
        color: {PALETTE['ink']} !important;
        font-weight: 600;
        font-size: 0.9375rem;
        letter-spacing: -0.01em;
    }}
    .eco-rec p {{
        color: {PALETTE['ink_secondary']} !important;
        font-size: 0.9375rem;
        line-height: 1.65;
        margin: 0;
    }}
    .eco-rec code {{
        font-family: 'JetBrains Mono', monospace;
        background: {PALETTE['surface_raised']};
        color: {PALETTE['accent_bright']};
        padding: 2px 7px;
        border-radius: 6px;
        border: 1px solid {PALETTE['border']};
        font-size: 0.8125rem;
        font-weight: 500;
    }}

    .eco-info {{
        background: {PALETTE['surface']};
        border: 1px solid {PALETTE['border']};
        border-radius: 14px;
        padding: 1.25rem 1.5rem;
        color: {PALETTE['ink_secondary']};
        font-size: 0.9375rem;
        line-height: 1.55;
    }}

    /* ─── OOD warning ─── */
    .eco-ood {{
        background: linear-gradient(135deg, {PALETTE['warn_glow']} 0%, rgba(245,165,36,0.015) 100%);
        border: 1px solid rgba(245,165,36,0.22);
        border-radius: 12px;
        padding: 0.9rem 1.125rem;
        font-size: 0.875rem;
        color: {PALETTE['warn']} !important;
        display: flex;
        align-items: center;
        gap: 10px;
        margin-bottom: 1.5rem;
    }}
    .eco-ood strong {{
        color: {PALETTE['warn']} !important;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.8125rem;
        font-weight: 500;
    }}

    /* ─── Section labels ─── */
    .section-label {{
        font-size: 0.68rem !important;
        font-weight: 600 !important;
        text-transform: uppercase;
        letter-spacing: 0.13em;
        color: {PALETTE['ink_muted']} !important;
        margin: 2rem 0 0.875rem 0 !important;
        display: flex !important;
        align-items: center;
        gap: 12px;
    }}
    .section-label::after {{
        content: '';
        flex: 1;
        height: 1px;
        background: {PALETTE['border']};
    }}

    /* ─── Plotly chart container — behave like a card ─── */
    [data-testid="stPlotlyChart"] > div {{
        background: {PALETTE['surface']};
        border: 1px solid {PALETTE['border']};
        border-radius: 14px;
        padding: 0.5rem;
    }}

    /* ─── Captions ─── */
    [data-testid="stCaptionContainer"],
    .stCaption {{
        color: {PALETTE['ink_muted']} !important;
        font-size: 0.875rem !important;
        line-height: 1.55 !important;
        margin-bottom: 0.5rem !important;
    }}

    /* ─── Expander ─── */
    [data-testid="stExpander"] {{
        background: {PALETTE['surface']};
        border: 1px solid {PALETTE['border']};
        border-radius: 12px;
        margin-top: 1rem;
    }}
    [data-testid="stExpander"] summary,
    [data-testid="stExpander"] details > summary {{
        color: {PALETTE['ink']} !important;
        font-weight: 500;
        padding: 0.875rem 1rem !important;
    }}
    [data-testid="stExpander"] summary:hover {{
        background: {PALETTE['surface_raised']};
    }}
    [data-testid="stExpander"] p,
    [data-testid="stExpander"] li {{
        color: {PALETTE['ink_secondary']} !important;
        font-size: 0.9rem;
        line-height: 1.6;
    }}
    [data-testid="stExpander"] strong {{
        color: {PALETTE['ink']} !important;
    }}

    /* ─── Divider ─── */
    hr {{
        border: none;
        border-top: 1px solid {PALETTE['border']};
        margin: 2rem 0;
    }}

    /* ─── Scrollbar ─── */
    ::-webkit-scrollbar {{ width: 10px; height: 10px; }}
    ::-webkit-scrollbar-track {{ background: {PALETTE['bg']}; }}
    ::-webkit-scrollbar-thumb {{
        background: {PALETTE['border_strong']};
        border-radius: 6px;
    }}
    ::-webkit-scrollbar-thumb:hover {{ background: {PALETTE['ink_subtle']}; }}

    /* ─── Streamlit alert fallback ─── */
    [data-testid="stAlert"] {{
        background: {PALETTE['surface']} !important;
        border: 1px solid {PALETTE['border']} !important;
        border-radius: 12px !important;
        color: {PALETTE['ink_secondary']} !important;
    }}
    [data-testid="stAlert"] p {{ color: {PALETTE['ink_secondary']} !important; }}

    /* Spinner */
    .stSpinner > div > div {{
        border-top-color: {PALETTE['accent']} !important;
    }}
    </style>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Plotly layout primitives — unified dark theme
# ─────────────────────────────────────────────────────────────────────────────
PLOT_LAYOUT = dict(
    plot_bgcolor="rgba(0,0,0,0)",
    paper_bgcolor="rgba(0,0,0,0)",
    font=dict(
        family="Inter, -apple-system, sans-serif",
        color=PALETTE["ink_secondary"],
        size=12,
    ),
    margin=dict(l=16, r=16, t=40, b=16),
    hoverlabel=dict(
        bgcolor=PALETTE["surface_raised"],
        bordercolor=PALETTE["border_strong"],
        font_size=12,
        font_family="Inter",
        font_color=PALETTE["ink"],
    ),
)

def apply_axis_style(fig):
    fig.update_xaxes(
        showgrid=True,
        gridcolor=PALETTE["grid"],
        gridwidth=1,
        zeroline=False,
        showline=False,
        tickfont=dict(color=PALETTE["ink_muted"], size=11, family="JetBrains Mono"),
        title_font=dict(color=PALETTE["ink_muted"], size=12, family="Inter"),
        title_standoff=14,
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor=PALETTE["grid"],
        gridwidth=1,
        zeroline=False,
        showline=False,
        tickfont=dict(color=PALETTE["ink_muted"], size=11, family="JetBrains Mono"),
        title_font=dict(color=PALETTE["ink_muted"], size=12, family="Inter"),
        title_standoff=14,
    )
    fig.update_layout(
        legend=dict(
            font=dict(color=PALETTE["ink_secondary"], size=11, family="Inter"),
            bgcolor="rgba(0,0,0,0)",
            bordercolor="rgba(0,0,0,0)",
        )
    )
    return fig

# ─────────────────────────────────────────────────────────────────────────────
# Plots
# ─────────────────────────────────────────────────────────────────────────────
def plot_optimisation_frontier(v_space, pe_mean, pe_std, v_current, pe_current, v_best, pe_best):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=np.concatenate([v_space, v_space[::-1]]),
        y=np.concatenate([pe_mean + pe_std, (pe_mean - pe_std)[::-1]]),
        fill="toself",
        fillcolor="rgba(52, 211, 153, 0.14)",
        line=dict(color="rgba(0,0,0,0)"),
        showlegend=True,
        name="±1σ uncertainty",
        hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=v_space,
        y=pe_mean,
        mode="lines",
        line=dict(color=PALETTE["accent_bright"], width=2.5),
        name="Predicted output",
    ))
    fig.add_trace(go.Scatter(
        x=[v_current],
        y=[pe_current],
        mode="markers",
        marker=dict(
            color=PALETTE["warn"],
            size=12,
            line=dict(color=PALETTE["bg"], width=2),
        ),
        name="Current",
    ))
    fig.add_trace(go.Scatter(
        x=[v_best],
        y=[pe_best],
        mode="markers",
        marker=dict(
            color=PALETTE["accent_bright"],
            size=14,
            symbol="diamond",
            line=dict(color=PALETTE["bg"], width=2),
        ),
        name="Optimal",
    ))
    fig.update_layout(
        **PLOT_LAYOUT,
        xaxis_title="Exhaust Vacuum (cm Hg)",
        yaxis_title="Predicted Output (MW)",
        height=380,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    apply_axis_style(fig)
    return fig

def plot_feature_importance(fi_df):
    fig = go.Figure(go.Bar(
        x=fi_df["importance"],
        y=fi_df["feature"],
        orientation="h",
        marker=dict(
            color=PALETTE["accent"],
            line=dict(color=PALETTE["accent_bright"], width=0),
        ),
        text=[f"{v*100:.1f}%" for v in fi_df["importance"]],
        textposition="outside",
        textfont=dict(color=PALETTE["ink"], size=11, family="JetBrains Mono"),
        hovertemplate="<b>%{y}</b><br>%{x:.1%}<extra></extra>",
    ))
    fig.update_layout(
        **PLOT_LAYOUT,
        height=240,
        xaxis_title="Importance",
        yaxis_title=None,
    )
    apply_axis_style(fig)
    fig.update_xaxes(tickformat=".0%")
    fig.update_yaxes(autorange="reversed")
    return fig

def plot_tornado(tornado_df, baseline_pe):
    fig = go.Figure()
    for _, row in tornado_df.iterrows():
        lo = row["pe_min"] - baseline_pe
        hi = row["pe_max"] - baseline_pe
        fig.add_trace(go.Bar(
            y=[row["feature"]],
            x=[hi - lo],
            base=lo,
            orientation="h",
            marker=dict(color=PALETTE["accent"], line=dict(color=PALETTE["accent"], width=0)),
            showlegend=False,
            hovertemplate=f"<b>{row['feature']}</b><br>Δ{lo:+.2f} to Δ{hi:+.2f} MW<extra></extra>",
        ))
    fig.add_vline(x=0, line_color=PALETTE["border_strong"], line_width=1)
    fig.update_layout(
        **PLOT_LAYOUT,
        height=240,
        xaxis_title="Δ Output achievable by varying this feature alone (MW)",
        yaxis_title=None,
        barmode="overlay",
    )
    apply_axis_style(fig)
    return fig

def plot_pe_distribution(df, current_pe, best_pe):
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=df["PE"],
        nbinsx=50,
        marker=dict(
            color="rgba(16, 185, 129, 0.5)",
            line=dict(color=PALETTE["accent"], width=1),
        ),
        name="Historical output",
        hovertemplate="%{x:.1f} MW<br>%{y} obs<extra></extra>",
    ))
    fig.add_vline(
        x=current_pe,
        line_color=PALETTE["warn"],
        line_width=2,
        annotation_text="Current",
        annotation_position="top",
        annotation_font=dict(color=PALETTE["warn"], size=11, family="Inter"),
    )
    fig.add_vline(
        x=best_pe,
        line_color=PALETTE["accent_bright"],
        line_width=2,
        line_dash="dash",
        annotation_text="Optimal",
        annotation_position="top",
        annotation_font=dict(color=PALETTE["accent_bright"], size=11, family="Inter"),
    )
    fig.update_layout(
        **PLOT_LAYOUT,
        height=280,
        xaxis_title="Energy Output (MW)",
        yaxis_title="Frequency",
        showlegend=False,
        bargap=0.02,
    )
    apply_axis_style(fig)
    return fig

def plot_envelope(at_axis, v_axis, Z, at_current, v_current, v_best):
    fig = go.Figure(go.Heatmap(
        x=at_axis,
        y=v_axis,
        z=Z,
        colorscale=HEATMAP_SCALE,
        colorbar=dict(
            title=dict(text="MW", font=dict(color=PALETTE["ink_muted"], size=11)),
            thickness=10,
            len=0.75,
            tickfont=dict(color=PALETTE["ink_muted"], size=10, family="JetBrains Mono"),
            outlinewidth=0,
            bgcolor="rgba(0,0,0,0)",
        ),
        hovertemplate="AT: %{x:.1f}°C<br>V: %{y:.1f} cm Hg<br>Output: %{z:.1f} MW<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=[at_current],
        y=[v_current],
        mode="markers",
        marker=dict(
            color=PALETTE["warn"],
            size=13,
            line=dict(color=PALETTE["bg"], width=2),
        ),
        name="Current",
    ))
    fig.add_trace(go.Scatter(
        x=[at_current],
        y=[v_best],
        mode="markers",
        marker=dict(
            color=PALETTE["ink"],
            size=14,
            symbol="diamond",
            line=dict(color=PALETTE["bg"], width=2),
        ),
        name="Optimal",
    ))
    fig.update_layout(
        **PLOT_LAYOUT,
        height=380,
        xaxis_title="Ambient Temperature (°C)",
        yaxis_title="Exhaust Vacuum (cm Hg)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    apply_axis_style(fig)
    return fig

def plot_similar_cases(neighbour_pes, current_pe):
    fig = go.Figure()
    fig.add_trace(go.Box(
        x=neighbour_pes,
        boxpoints="all",
        pointpos=0,
        jitter=0.5,
        marker=dict(color=PALETTE["accent_bright"], size=4, opacity=0.55),
        line=dict(color=PALETTE["accent"]),
        fillcolor="rgba(16, 185, 129, 0.12)",
        name="Similar historical conditions",
        hovertemplate="%{x:.1f} MW<extra></extra>",
    ))
    fig.add_vline(
        x=current_pe,
        line_color=PALETTE["warn"],
        line_width=2,
        annotation_text="Current prediction",
        annotation_font=dict(color=PALETTE["warn"], size=11, family="Inter"),
    )
    fig.update_layout(
        **PLOT_LAYOUT,
        height=200,
        xaxis_title="Recorded Output (MW)",
        yaxis_title=None,
        showlegend=False,
    )
    apply_axis_style(fig)
    fig.update_yaxes(visible=False)
    return fig

def plot_co2_cumulative(months, co2_cum):
    fig = go.Figure(go.Scatter(
        x=months,
        y=co2_cum,
        mode="lines+markers",
        fill="tozeroy",
        line=dict(color=PALETTE["accent_bright"], width=2.5),
        fillcolor="rgba(52, 211, 153, 0.14)",
        marker=dict(
            size=7,
            color=PALETTE["accent_bright"],
            line=dict(color=PALETTE["bg"], width=1.5),
        ),
        hovertemplate="Month %{x}<br><b>%{y:,.0f} t CO₂</b><extra></extra>",
    ))
    fig.update_layout(
        **PLOT_LAYOUT,
        height=300,
        xaxis_title="Month",
        yaxis_title="Cumulative CO₂ avoided (tonnes)",
    )
    apply_axis_style(fig)
    return fig

# ─────────────────────────────────────────────────────────────────────────────
# App
# ─────────────────────────────────────────────────────────────────────────────
def main():
    inject_css()

    # ——— Sidebar ———
    with st.sidebar:
        st.markdown("""
        <div class="sb-brand">
            <div class="sb-brand-mark">◆</div>
            <div class="sb-brand-text">EcoOptimizer</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<div class="sb-label">Data source</div>', unsafe_allow_html=True)
        data_path = st.text_input("Dataset path", "data/Data.csv")

        with st.spinner("Training model..."):
            model, df, metrics = load_and_train(data_path)

        st.markdown('<div class="sb-label">Environmental · uncontrollable</div>', unsafe_allow_html=True)
        AT = st.slider("Ambient Temperature (°C)",
                       float(df.AT.min()), float(df.AT.max()), float(df.AT.mean()))
        AP = st.slider("Ambient Pressure (mbar)",
                       float(df.AP.min()), float(df.AP.max()), float(df.AP.mean()))
        RH = st.slider("Relative Humidity (%)",
                       float(df.RH.min()), float(df.RH.max()), float(df.RH.mean()))

        st.markdown('<div class="sb-label">Controllable</div>', unsafe_allow_html=True)
        V_current = st.slider("Exhaust Vacuum (cm Hg)",
                              float(df.V.min()), float(df.V.max()), float(df.V.mean()))

        st.markdown('<div class="sb-label">Model health</div>', unsafe_allow_html=True)
        st.markdown(f"""
        <div class="sb-metric-grid">
            <div class="sb-metric">
                <div class="l">R²</div>
                <div class="v">{metrics['r2']:.3f}</div>
            </div>
            <div class="sb-metric">
                <div class="l">MAE</div>
                <div class="v">{metrics['mae']:.2f}</div>
            </div>
        </div>
        <div class="sb-caption">Trained on {metrics['n_train']:,} rows · tested on {metrics['n_test']:,}</div>
        """, unsafe_allow_html=True)

    # ——— Computations ———
    pe_mean_current, pe_std_current = predict_with_uncertainty(model, AT, V_current, AP, RH)
    best_V, best_PE, v_space, pe_mean, pe_std = optimize_vacuum_with_band(
        model, AT, AP, RH, df.V.min(), df.V.max()
    )
    gain_mw = best_PE - pe_mean_current
    gain_pct = (gain_mw / pe_mean_current) * 100
    percentile = historical_percentile(pe_mean_current, df)
    ood = ood_score(AT, V_current, AP, RH, df)
    ood_flags = [f for f, info in ood.items() if not info["ok"]]

    # ——— Hero ———
    st.markdown(f"""
    <div class="hero">
        <div class="hero-badge">
            <span class="dot"></span>
            Predictive Energy Optimization
        </div>
        <h1 class="hero-title">EcoOptimizer</h1>
        <p class="hero-sub">
            Model-driven recommendations for sustainable power generation — trained on plant
            telemetry, tuned against the uncertainty band, and surfaced in real time.
        </p>
        <div class="hero-status">
            <div class="item">
                <span class="label">Model R²</span>
                <span class="value">{metrics['r2']:.3f}</span>
            </div>
            <div class="item">
                <span class="label">MAE</span>
                <span class="value">{metrics['mae']:.2f} MW</span>
            </div>
            <div class="item">
                <span class="label">Training set</span>
                <span class="value">{metrics['n_train']:,} rows</span>
            </div>
            <div class="item">
                <span class="label">Status</span>
                <span class="value"><span class="live-dot"></span>Live</span>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if ood_flags:
        st.markdown(
            f'<div class="eco-ood">⚠&nbsp;&nbsp;Out-of-distribution inputs: '
            f'<strong>{", ".join(ood_flags)}</strong> — predictions may be less reliable '
            f'outside the training envelope.</div>',
            unsafe_allow_html=True,
        )

    # ——— Tabs ———
    tab_overview, tab_analysis, tab_impact = st.tabs(["Overview", "Analysis", "Impact"])

    # ═════ OVERVIEW ═════
    with tab_overview:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Current Output", f"{pe_mean_current:.1f} MW", f"±{pe_std_current:.2f} σ")
        c2.metric("Optimised Output", f"{best_PE:.1f} MW", f"+{gain_mw:.2f} MW")
        c3.metric("Efficiency Gain", f"+{gain_pct:.2f}%")
        c4.metric("Historical Rank", f"P{percentile:.0f}",
                  help="Percentile of current output in dataset")

        st.markdown('<span class="section-label">Recommendation</span>', unsafe_allow_html=True)
        if gain_pct > 0.1:
            st.markdown(f"""
            <div class="eco-rec">
                <div class="eco-rec-header">
                    <span class="eco-rec-dot"></span>
                    <span class="eco-rec-title">Optimisation opportunity detected</span>
                </div>
                <p>Current vacuum is <code>{V_current:.2f} cm Hg</code>.
                Adjust to <code>{best_V:.2f} cm Hg</code> under current conditions
                (AT {AT:.1f}°C · AP {AP:.1f} mbar · RH {RH:.0f}%) to recover
                <code>+{gain_mw:.2f} MW</code>.</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(
                '<div class="eco-info">Plant is operating near-optimal for current conditions. '
                'No actionable gain available within the training envelope.</div>',
                unsafe_allow_html=True,
            )

        st.markdown('<span class="section-label">Optimisation frontier</span>', unsafe_allow_html=True)
        st.plotly_chart(
            plot_optimisation_frontier(v_space, pe_mean, pe_std, V_current,
                                       pe_mean_current, best_V, best_PE),
            use_container_width=True,
        )

    # ═════ ANALYSIS ═════
    with tab_analysis:
        col_l, col_r = st.columns([1, 1], gap="large")

        with col_l:
            st.markdown('<span class="section-label">What matters most</span>', unsafe_allow_html=True)
            st.caption("Global feature importance learned by the Random Forest.")
            st.plotly_chart(
                plot_feature_importance(feature_importance(model)),
                use_container_width=True,
            )

            st.markdown('<span class="section-label">Local sensitivity</span>', unsafe_allow_html=True)
            st.caption("How much output each variable alone can swing from current state.")
            df_stats = {f"{f}_min": float(df[f].min()) for f in FEATURES}
            df_stats.update({f"{f}_max": float(df[f].max()) for f in FEATURES})
            sens = sensitivity_analysis(model, AT, V_current, AP, RH, df_stats)
            tornado = tornado_data(sens, {"AT": AT, "V": V_current, "AP": AP, "RH": RH})
            st.plotly_chart(plot_tornado(tornado, pe_mean_current), use_container_width=True)

        with col_r:
            st.markdown('<span class="section-label">Historical output distribution</span>',
                        unsafe_allow_html=True)
            st.caption(f"Current prediction sits at the **{percentile:.0f}th percentile** "
                       f"of all recorded conditions.")
            st.plotly_chart(
                plot_pe_distribution(df, pe_mean_current, best_PE),
                use_container_width=True,
            )

            st.markdown('<span class="section-label">Similar historical conditions</span>',
                        unsafe_allow_html=True)
            neighbours = find_similar_conditions(model, df, AT, V_current, AP, RH, k=50)
            st.caption(
                f"Actual output recorded in the 50 closest historical cases. "
                f"Mean {neighbours.mean():.1f} MW · range {neighbours.min():.1f}–{neighbours.max():.1f}."
            )
            st.plotly_chart(
                plot_similar_cases(neighbours, pe_mean_current),
                use_container_width=True,
            )

        st.markdown('<span class="section-label">Operational envelope · V × AT</span>',
                    unsafe_allow_html=True)
        st.caption("Predicted output across the vacuum-temperature plane, "
                   "with AP and RH fixed at current values.")
        at_axis, v_axis, Z = operating_envelope(
            model, AP, RH,
            at_range=(df.AT.min(), df.AT.max()),
            v_range=(df.V.min(), df.V.max()),
        )
        st.plotly_chart(
            plot_envelope(at_axis, v_axis, Z, AT, V_current, best_V),
            use_container_width=True,
        )

    # ═════ IMPACT ═════
    with tab_impact:
        st.markdown('<span class="section-label">If sustained for 1 year</span>',
                    unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        c1.metric("CO₂ avoided", f"{co2_equivalent(gain_mw):,.0f} t")
        c2.metric("Homes powered (daily)", f"{homes_powered(gain_mw):,.0f}")
        c3.metric("Revenue gain (annual)", f"${revenue_impact(gain_mw)/1e6:,.2f}M")

        st.markdown('<span class="section-label">Cumulative CO₂ avoided</span>',
                    unsafe_allow_html=True)
        months = np.arange(1, 13)
        co2_cum = np.array([co2_equivalent(gain_mw, hours=24 * 30 * m) for m in months])
        st.plotly_chart(plot_co2_cumulative(months, co2_cum), use_container_width=True)

        with st.expander("Assumptions"):
            st.markdown("""
            - **Emission factor:** 0.40 tonnes CO₂ / MWh (natural gas combined cycle, IEA 2023)
            - **Home consumption:** 900 kWh/month (US EIA average)
            - **Electricity price:** $50/MWh (wholesale, indicative)
            - **Projection:** assumes the efficiency gain is sustainable around the clock, which is optimistic — real gains vary with load and ambient conditions.
            """)

if __name__ == "__main__":
    main()
