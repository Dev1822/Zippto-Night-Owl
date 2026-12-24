"""Consistent chart palette and formatting helpers (Navy + Teal, light theme)."""
from __future__ import annotations

import plotly.graph_objects as go

NAVY = "#0f172a"
SLATE = "#475569"
TEAL = "#0d9488"
TEAL_LIGHT = "#5eead4"
BLUE = "#1d4ed8"
RED = "#dc2626"
AMBER = "#d97706"
BORDER = "#e2e8f0"
BG_LIGHT = "#f8fafc"

COLOR_MAP = {
    "Night": NAVY,
    "Day": TEAL,
    "free_delivery": RED,
    "control": TEAL,
    "Bengaluru": "#0f172a",
    "Mumbai": "#0d9488",
    "Gurugram": "#d97706",
    "Hyderabad": "#dc2626",
}


def format_inr(value: float, compact: bool = False) -> str:
    """Format INR with Indian lakh/crore compactness when requested."""
    sign = "−" if value < 0 else ""
    av = abs(value)
    if compact:
        if av >= 1e7:
            return f"{sign}₹{av / 1e7:.2f} Cr"
        if av >= 1e5:
            return f"{sign}₹{av / 1e5:.2f} L"
        if av >= 1e3:
            return f"{sign}₹{av / 1e3:.1f} K"
    return f"{sign}₹{av:,.2f}"


def style_plotly(fig: go.Figure, title: str = "", height: int = 340, y_title: str = "", x_title: str = "") -> go.Figure:
    """Apply clean, consistent corporate typography and spacing."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color=NAVY), x=0.0, xanchor="left"),
        height=height,
        margin=dict(t=46, b=36, l=46, r=20),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(family="sans-serif", size=12, color=NAVY),
        yaxis=dict(title=y_title, gridcolor="#f1f5f9", zerolinecolor="#cbd5e1"),
        xaxis=dict(title=x_title, gridcolor="#f8fafc"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    return fig
