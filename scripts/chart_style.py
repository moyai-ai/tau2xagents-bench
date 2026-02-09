"""
Chart Styling Module

Converts the Tailwind CSS theme from reports/style/ to matplotlib styling.
Based on OKLCH color values from globals.css.

OKLCH to Hex conversions (approximate):
- oklch(L C H) where L=lightness, C=chroma, H=hue angle
"""

import matplotlib.pyplot as plt
import matplotlib as mpl
from cycler import cycler

# =============================================================================
# COLOR PALETTE (converted from OKLCH in globals.css)
# =============================================================================

# Light theme colors
COLORS_LIGHT = {
    # Base colors
    "background": "#FFFFFF",           # oklch(1 0 0)
    "foreground": "#1A1D2E",           # oklch(0.13 0.028 261.692)
    "card": "#FFFFFF",
    "card_foreground": "#1A1D2E",

    # Primary - Teal
    "primary": "#2D9596",              # oklch(0.60 0.10 185)
    "primary_foreground": "#F5FAFA",   # oklch(0.98 0.01 181)

    # Secondary - Light gray
    "secondary": "#F4F4F5",            # oklch(0.967 0.001 286.375)
    "secondary_foreground": "#1A1D2E",

    # Muted
    "muted": "#F3F4F6",                # oklch(0.967 0.003 264.542)
    "muted_foreground": "#6B7280",     # oklch(0.55 0.02 261)

    # Destructive - Red/Orange
    "destructive": "#E63946",          # oklch(0.577 0.245 27.325)
    "destructive_foreground": "#F5FAFA",

    # Border
    "border": "#E5E7EB",               # oklch(0.928 0.006 264.531)

    # Chart colors
    "chart_1": "#2D9596",              # oklch(0.60 0.10 185) - Teal primary
    "chart_2": "#1C7C92",              # oklch(0.55 0.12 195) - Blue-teal
    "chart_3": "#6DC5B6",              # oklch(0.70 0.08 175) - Light teal
    "chart_4": "#7B68EE",              # oklch(0.65 0.15 280) - Purple accent
    "chart_5": "#D97545",              # oklch(0.60 0.12 45) - Orange accent

    # Additional semantic colors
    "success": "#2D9596",              # Same as primary (teal)
    "warning": "#D97545",              # Orange
    "error": "#E63946",                # Destructive red
}

# Dark theme colors
COLORS_DARK = {
    # Base colors
    "background": "#1A1D2E",           # oklch(0.13 0.028 261.692)
    "foreground": "#F0F1F3",           # oklch(0.95 0.01 264)
    "card": "#2A2D40",                 # oklch(0.21 0.034 264.665)
    "card_foreground": "#F0F1F3",

    # Primary - Lighter Teal
    "primary": "#3DB9BA",              # oklch(0.70 0.12 183)
    "primary_foreground": "#1A1D2E",

    # Secondary
    "secondary": "#2E3244",            # oklch(0.25 0.03 264)
    "secondary_foreground": "#F0F1F3",

    # Muted
    "muted": "#2E3244",
    "muted_foreground": "#9CA3AF",     # oklch(0.65 0.02 264)

    # Destructive
    "destructive": "#F87171",          # oklch(0.704 0.191 22.216)
    "destructive_foreground": "#F0F1F3",

    # Border
    "border": "#374151",               # oklch(1 0 0 / 10%)

    # Chart colors (brighter for dark mode)
    "chart_1": "#3DB9BA",              # oklch(0.70 0.12 183)
    "chart_2": "#2E9AAF",              # oklch(0.65 0.14 195)
    "chart_3": "#8DD8CC",              # oklch(0.80 0.08 175)
    "chart_4": "#9B8AEE",              # oklch(0.75 0.15 280)
    "chart_5": "#E8955D",              # oklch(0.70 0.12 45)

    # Additional semantic colors
    "success": "#3DB9BA",
    "warning": "#E8955D",
    "error": "#F87171",
}

# Default to light theme
COLORS = COLORS_LIGHT


def get_chart_colors(n: int = 5, theme: str = "light") -> list[str]:
    """Get a list of chart colors."""
    colors = COLORS_LIGHT if theme == "light" else COLORS_DARK
    chart_colors = [
        colors["chart_1"],
        colors["chart_2"],
        colors["chart_3"],
        colors["chart_4"],
        colors["chart_5"],
    ]
    # Cycle if more colors needed
    return (chart_colors * ((n // 5) + 1))[:n]


def get_success_failure_colors(theme: str = "light") -> tuple[str, str]:
    """Get colors for success (green/teal) and failure (red)."""
    colors = COLORS_LIGHT if theme == "light" else COLORS_DARK
    return colors["success"], colors["error"]


def get_gradient_colors(n: int, base_color: str = "chart_1", theme: str = "light") -> list[str]:
    """Generate a gradient from light to dark of a base color."""
    colors = COLORS_LIGHT if theme == "light" else COLORS_DARK
    base = colors.get(base_color, colors["chart_1"])

    # Create gradient by adjusting lightness
    # This is a simplified version - for production, use colorspacious
    from matplotlib.colors import to_rgb, to_hex
    r, g, b = to_rgb(base)

    gradients = []
    for i in range(n):
        factor = 0.4 + (0.6 * i / max(n - 1, 1))  # 0.4 to 1.0
        gradients.append(to_hex((r * factor, g * factor, b * factor)))

    return gradients


def apply_style(theme: str = "light"):
    """Apply the custom style to matplotlib."""
    colors = COLORS_LIGHT if theme == "light" else COLORS_DARK

    # Set the style parameters
    plt.rcParams.update({
        # Figure
        "figure.facecolor": colors["background"],
        "figure.edgecolor": colors["border"],
        "figure.figsize": (12, 7),
        "figure.dpi": 150,

        # Axes
        "axes.facecolor": colors["background"],
        "axes.edgecolor": colors["border"],
        "axes.labelcolor": colors["foreground"],
        "axes.titlecolor": colors["foreground"],
        "axes.titlesize": 14,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "axes.labelweight": "medium",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.prop_cycle": cycler(color=get_chart_colors(5, theme)),

        # Grid
        "grid.color": colors["border"],
        "grid.linestyle": "-",
        "grid.linewidth": 0.5,
        "grid.alpha": 0.7,

        # Ticks
        "xtick.color": colors["muted_foreground"],
        "ytick.color": colors["muted_foreground"],
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,

        # Text
        "text.color": colors["foreground"],
        "font.family": ["Arial", "Helvetica", "sans-serif"],
        "font.size": 10,

        # Legend
        "legend.facecolor": colors["card"],
        "legend.edgecolor": colors["border"],
        "legend.fontsize": 10,
        "legend.framealpha": 0.9,

        # Savefig
        "savefig.facecolor": colors["background"],
        "savefig.edgecolor": colors["background"],
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.2,
    })


def create_styled_figure(figsize: tuple = (12, 7), theme: str = "light"):
    """Create a figure with the custom style applied."""
    apply_style(theme)
    fig, ax = plt.subplots(figsize=figsize)
    return fig, ax


# =============================================================================
# CONVENIENCE FUNCTIONS FOR COMMON CHART TYPES
# =============================================================================

def style_bar_chart(ax, theme: str = "light"):
    """Apply additional styling specific to bar charts."""
    colors = COLORS_LIGHT if theme == "light" else COLORS_DARK
    ax.spines["bottom"].set_color(colors["border"])
    ax.spines["left"].set_color(colors["border"])


def style_horizontal_bar_chart(ax, theme: str = "light"):
    """Apply additional styling specific to horizontal bar charts."""
    colors = COLORS_LIGHT if theme == "light" else COLORS_DARK
    ax.spines["bottom"].set_color(colors["border"])
    ax.spines["left"].set_color(colors["border"])
    ax.invert_yaxis()  # Labels read top-to-bottom


def add_value_labels(ax, bars, fmt: str = "{:.1f}", offset: int = 3,
                     theme: str = "light", horizontal: bool = False):
    """Add value labels to bar charts."""
    colors = COLORS_LIGHT if theme == "light" else COLORS_DARK

    for bar in bars:
        if horizontal:
            width = bar.get_width()
            ax.annotate(fmt.format(width),
                        xy=(width, bar.get_y() + bar.get_height()/2),
                        xytext=(offset, 0), textcoords="offset points",
                        ha='left', va='center', fontsize=9,
                        color=colors["muted_foreground"])
        else:
            height = bar.get_height()
            ax.annotate(fmt.format(height),
                        xy=(bar.get_x() + bar.get_width()/2, height),
                        xytext=(0, offset), textcoords="offset points",
                        ha='center', va='bottom', fontsize=9,
                        color=colors["foreground"], weight='bold')


# =============================================================================
# EXAMPLE USAGE
# =============================================================================

if __name__ == "__main__":
    import numpy as np

    # Demo the style
    apply_style("light")

    # Create sample data
    categories = ["Airline", "Retail", "Telecom"]
    success = [131, 379, 253]
    failure = [69, 77, 203]

    fig, ax = plt.subplots(figsize=(10, 6))

    x = np.arange(len(categories))
    width = 0.35

    success_color, failure_color = get_success_failure_colors()

    bars1 = ax.bar(x - width/2, success, width, label='Success', color=success_color)
    bars2 = ax.bar(x + width/2, failure, width, label='Failure', color=failure_color)

    ax.set_xlabel('Domain')
    ax.set_ylabel('Count')
    ax.set_title('Tau2-Bench Outcome Breakdown')
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.legend()

    add_value_labels(ax, bars1)
    add_value_labels(ax, bars2)

    plt.tight_layout()
    plt.savefig("style_demo.png")
    print("Saved style_demo.png")
