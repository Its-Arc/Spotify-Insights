"""
Shared Plotly chart theme matching the Spotify dark UI.
"""
import plotly.graph_objects as go
import plotly.io as pio

SPOTIFY_GREEN = "#1DB954"
BG_CARD       = "#242424"
BG_PRIMARY    = "#121212"
TEXT_PRIMARY  = "#FFFFFF"
TEXT_SECONDARY= "#B3B3B3"
BORDER        = "#333333"

ACCENT_PALETTE = [
    "#1DB954","#1ed760","#17a349","#0f7a36",
    "#4dd886","#7ee8a2","#a8f0bf","#d1f9e0",
]

GENRE_COLORS = {
    "Pop":       "#1DB954",
    "Hip-Hop":   "#E91429",
    "Rock":      "#509BF5",
    "EDM":       "#F59B0D",
    "R&B":       "#AF2896",
    "Classical": "#B49BC8",
    "Jazz":      "#E8B400",
    "Latin":     "#FF6437",
}

DEVICE_COLORS = {"mobile": "#1DB954","desktop":"#509BF5","tablet":"#F59B0D"}


def base_layout(**kwargs) -> dict:
    d = dict(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color=TEXT_PRIMARY),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            bordercolor=BORDER,
            font=dict(color=TEXT_SECONDARY, size=12),
        ),
        margin=dict(l=12, r=12, t=40, b=12),
        hoverlabel=dict(
            bgcolor=BG_CARD,
            bordercolor=BORDER,
            font_size=13,
            font_family="Inter, sans-serif",
        )
    )
    d.update(kwargs)
    return d


def axis_style(title_text: str = "", show_grid: bool = True) -> dict:
    return dict(
        title_text=title_text,
        title_font=dict(size=12, color=TEXT_SECONDARY),
        tickfont=dict(size=11, color=TEXT_SECONDARY),
        gridcolor=BORDER if show_grid else "rgba(0,0,0,0)",
        linecolor=BORDER,
        showgrid=show_grid,
        zeroline=False,
    )
