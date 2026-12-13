"""Every figure in the README and write-up. Each title is the chart's one-sentence takeaway.

Static PNGs (README / Quarto), rendered in a light and a dark variant. Colors follow the
dataviz method: fixed categorical slots validated for color-vision deficiency (blue, orange,
aqua; first three slots pass all-pairs in both modes), recessive hairline grids, text in ink
tokens never in series colors, and a legend for every multi-series chart. Entities keep one
color everywhere: MLB is always blue, AAA always orange.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.axes import Axes
from matplotlib.figure import Figure


@dataclass(frozen=True)
class Theme:
    name: str
    surface: str
    ink: str
    ink2: str
    muted: str
    grid: str
    axis: str
    mlb: str  # slot 1, blue
    aaa: str  # slot 2, orange
    third: str  # slot 3, aqua
    highlight: str  # one accent for "this one" (Charlotte): slot 2
    font: tuple[str, ...] = ("DejaVu Sans",)


LIGHT = Theme(
    "light",
    "#fcfcfb",
    "#0b0b0b",
    "#52514e",
    "#898781",
    "#e1e0d9",
    "#c3c2b7",
    "#2a78d6",
    "#eb6834",
    "#1baf7a",
    "#eb6834",
)
DARK = Theme(
    "dark",
    "#1a1a19",
    "#ffffff",
    "#c3c2b7",
    "#898781",
    "#2c2c2a",
    "#383835",
    "#3987e5",
    "#d95926",
    "#199e70",
    "#d95926",
)
# keenanjajeh.com: the site's own tokens (night background, ink, mist, edge) and Archivo.
# The dark categorical steps pass the palette validator against #0b0f19 (Day 7).
SITE = Theme(
    "site",
    "#0b0f19",
    "#e8edf2",
    "#94a3b8",
    "#94a3b8",
    "#1a2232",
    "#2a3444",
    "#3987e5",
    "#d95926",
    "#199e70",
    "#d95926",
    ("Archivo", "Helvetica Neue", "DejaVu Sans"),
)
THEMES = {LIGHT: "", DARK: "-dark", SITE: "-site"}

MARKER = 7.5  # points; >= 8px rendered at the save dpi


def _frame(t: Theme, height: float, width: float = 8.0) -> tuple[Figure, Axes]:
    fig, ax = plt.subplots(figsize=(width, height), dpi=150)
    fig.patch.set_facecolor(t.surface)
    ax.set_facecolor(t.surface)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(t.axis)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=t.muted, labelcolor=t.ink2, labelsize=9, length=0)
    ax.grid(True, color=t.grid, linewidth=0.8, linestyle="-")
    ax.set_axisbelow(True)
    return fig, ax


TITLE_SPACE_IN = 0.68  # inches reserved above the plot for title and subtitle


def _title(fig: Figure, ax: Axes, t: Theme, title: str, subtitle: str) -> None:
    """Title and subtitle anchored to the figure edge, so long y labels can't push them off."""
    h = fig.get_figheight()
    fig.text(0.015, 1 - 0.18 / h, title, fontsize=13, fontweight="semibold", color=t.ink,
             va="top", ha="left")  # fmt: skip
    fig.text(0.015, 1 - 0.47 / h, subtitle, fontsize=9.5, color=t.ink2, va="top", ha="left")


def _finish(fig: Figure) -> None:
    fig.tight_layout(rect=(0, 0, 1, 1 - TITLE_SPACE_IN / fig.get_figheight()))


def _legend(ax: Axes, t: Theme, loc: Any) -> None:
    leg = ax.legend(frameon=False, fontsize=9, labelcolor=t.ink2, loc=loc)
    for h in leg.legend_handles:
        if h is not None:
            h.set_alpha(1)


def _pct_axis(ax: Axes, axis: str = "x") -> None:
    fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%")
    (ax.xaxis if axis == "x" else ax.yaxis).set_major_formatter(fmt)


# --- 1. headline dumbbell ---


def dumbbell(df: pl.DataFrame, t: Theme) -> Figure:
    """df: full_name, aaa_rate, proj_median, proj_p10, proj_p90 (rates as fractions), one metric."""
    d = df.sort("proj_median")
    y = np.arange(d.height)
    fig, ax = _frame(t, height=0.32 * d.height + 1.6)
    a, m = 100 * d["aaa_rate"].to_numpy(), 100 * d["proj_median"].to_numpy()
    lo, hi = 100 * d["proj_p10"].to_numpy(), 100 * d["proj_p90"].to_numpy()
    ax.hlines(y, lo, hi, color=t.mlb, linewidth=2, alpha=0.35, label="2027 MLB 80% range")
    ax.hlines(y, a, m, color=t.axis, linewidth=1.2)
    ax.plot(a, y, "o", ms=MARKER, color=t.aaa, mec=t.surface, mew=1.5, label="2026 Triple-A")
    ax.plot(m, y, "o", ms=MARKER, color=t.mlb, mec=t.surface, mew=1.5, label="2027 MLB projection")
    ax.set_yticks(y, d["full_name"].to_list())
    ax.grid(axis="y", visible=False)
    _pct_axis(ax)
    gap = float(np.median(m - a))
    _title(
        fig,
        ax,
        t,
        f"Charlotte's hitters project to strike out about {gap:.0f} points more in MLB",
        "2026 Triple-A strikeout rate and projected 2027 MLB true-talent rate, 80% range",
    )
    _legend(ax, t, loc="lower right")
    _finish(fig)
    return fig


# --- 2. translation factors ---


def translation(df: pl.DataFrame, t: Theme) -> Figure:
    """df: label, median, p10, p90 (percentage-point change, AAA -> MLB, average hitter)."""
    d = df.reverse()
    y = np.arange(d.height)
    fig, ax = _frame(t, height=3.6)
    ax.axvline(0, color=t.axis, linewidth=1)
    ax.hlines(y, d["p10"], d["p90"], color=t.mlb, linewidth=2)
    ax.plot(d["median"], y, "o", ms=MARKER, color=t.mlb, mec=t.surface, mew=1.5)
    for yi, v in zip(y, d["median"].to_list(), strict=True):
        ax.text(v, yi + 0.28, f"{v:+.1f}", ha="center", fontsize=8.5, color=t.ink2)
    ax.set_yticks(y, d["label"].to_list())
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Change from Triple-A to MLB (percentage points)", color=t.ink2, fontsize=9)
    _title(
        fig,
        ax,
        t,
        "Plate discipline takes the hit in MLB; contact quality carries over",
        "Average hitter, International League to MLB, production model (80% interval)",
    )
    _finish(fig)
    return fig


# --- 3. coverage by MLB playing time ---


def coverage(df: pl.DataFrame, t: Theme) -> Figure:
    """df: model, low, mid, high (80% interval coverage as fractions)."""
    fig, ax = _frame(t, height=3.8, width=8.0)
    x = np.arange(3)
    colors = {"V1": t.aaa, "V2d": t.mlb}
    markers = {"V1": "s", "V2d": "o"}
    names = {"V1": "Bayesian v1 (B4 is nearly identical)", "V2d": "Production model (v2d)"}
    ax.axhline(80, color=t.muted, linewidth=1)
    ax.text(-0.15, 80.8, "80% target", va="bottom", fontsize=8.5, color=t.ink2)
    for r in df.iter_rows(named=True):
        vals = [100 * r[k] for k in ("low", "mid", "high")]
        ax.plot(
            x,
            vals,
            marker=markers[r["model"]],
            ms=MARKER,
            linewidth=2,
            color=colors[r["model"]],
            mec=t.surface,
            mew=1.5,
            label=names[r["model"]],
        )
        ax.text(2.08, vals[-1], r["model"], va="center", fontsize=8.5, color=t.ink2)
    ax.set_xticks(x, ["Least MLB playing time", "Middle", "Most"])
    ax.set_xlim(-0.2, 2.5)
    ax.set_ylim(50, 92)
    _pct_axis(ax, "y")
    ax.set_ylabel("Hitters inside their 80% range", color=t.ink2, fontsize=9)
    _title(
        fig,
        ax,
        t,
        "Season-to-season change made the ranges honest for everyday players",
        "Share of hitters whose next-season MLB rate fell inside the 80% range, all six skills",
    )
    _legend(ax, t, loc="lower left")
    _finish(fig)
    return fig


# --- 4. calibration ---


def calibration(df: pl.DataFrame, t: Theme) -> Figure:
    """df: model, projected, observed (fractions), one row per decile, metric fixed."""
    fig, ax = _frame(t, height=5.0, width=5.4)
    both = np.concatenate([df["projected"].to_numpy(), df["observed"].to_numpy()])
    lo, hi = 100 * float(both.min()) - 1, 100 * float(both.max()) + 1
    ax.plot([lo, hi], [lo, hi], color=t.muted, linewidth=1)
    styles = {
        "V2d": (t.mlb, "o", "Production model (v2d)"),
        "B3": (t.aaa, "s", "Marcel-style (B3)"),
    }
    for model, (c, mk, label) in styles.items():
        sub = df.filter(pl.col("model") == model).sort("projected")
        ax.plot(
            100 * sub["projected"],
            100 * sub["observed"],
            marker=mk,
            ms=MARKER,
            color=c,
            linewidth=2,
            mec=t.surface,
            mew=1.5,
            label=label,
        )
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(5))
    ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(5))
    _pct_axis(ax, "x")
    _pct_axis(ax, "y")
    ax.set_xlabel("Projected MLB strikeout rate (decile average)", color=t.ink2, fontsize=9)
    ax.set_ylabel("Observed MLB strikeout rate", color=t.ink2, fontsize=9)
    _title(
        fig,
        ax,
        t,
        "Projected strikeout rates land on the diagonal",
        "Hitters grouped by projection; validation seasons 2025 and 2026",
    )
    _legend(ax, t, loc="upper left")
    _finish(fig)
    return fig


# --- 5. shrinkage ---


def shrinkage(df: pl.DataFrame, t: Theme) -> Figure:
    """df: raw (2026 AAA rate), talent (posterior median AAA talent), pa."""
    fig, ax = _frame(t, height=5.6, width=7.0)
    raw, tal = 100 * df["raw"].to_numpy(), 100 * df["talent"].to_numpy()
    size = 4 + 40 * (df["pa"].to_numpy() / df["pa"].max())
    lo, hi = float(np.quantile(raw, 0.005)) - 2, float(np.quantile(raw, 0.995)) + 2
    ax.plot([lo, hi], [lo, hi], color=t.muted, linewidth=1)
    ax.scatter(raw, tal, s=size, color=t.aaa, alpha=0.55, edgecolors=t.surface, linewidths=0.6)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    _pct_axis(ax, "x")
    _pct_axis(ax, "y")
    ax.set_xlabel("2026 Triple-A strikeout rate, as observed", color=t.ink2, fontsize=9)
    ax.set_ylabel("Model's estimate of true talent", color=t.ink2, fontsize=9)
    _title(
        fig,
        ax,
        t,
        "Small samples get pulled toward average; full seasons hold",
        "Each dot is a 2026 Triple-A hitter with 20+ plate appearances, sized by PA",
    )
    _finish(fig)
    return fig


# --- 6. AAA park effects ---


def parks(df: pl.DataFrame, t: Theme, highlight: str) -> Figure:
    """df: venue, median, p10, p90 (points vs league-average park)."""
    d = df.sort("median")
    y = np.arange(d.height)
    fig, ax = _frame(t, height=0.24 * d.height + 1.6)
    ax.axvline(0, color=t.axis, linewidth=1)
    is_hi = (d["venue"] == highlight).to_numpy()
    for flag, color in ((False, t.muted), (True, t.highlight)):
        sel = is_hi == flag
        ax.hlines(
            y[sel],
            d["p10"].to_numpy()[sel],
            d["p90"].to_numpy()[sel],
            color=color,
            linewidth=2,
            alpha=0.5 if not flag else 1,
        )
        ax.plot(
            d["median"].to_numpy()[sel],
            y[sel],
            "o",
            ms=MARKER - 1.5,
            color=color,
            mec=t.surface,
            mew=1.2,
        )
    ax.set_yticks(y, d["venue"].to_list(), fontsize=7.5)
    ax.grid(axis="y", visible=False)
    for lbl in ax.get_yticklabels():
        if lbl.get_text() == highlight:
            lbl.set_fontweight("semibold")
            lbl.set_color(t.ink)
    ax.set_xlabel(
        "Hard-hit rate vs an average Triple-A park (percentage points)", color=t.ink2, fontsize=9
    )
    hv = d.filter(pl.col("venue") == highlight)
    med = d["median"].to_numpy()
    span = f"{med.min():+.1f} to {med.max():+.1f} points"
    if hv.height and abs(hv["median"][0]) < 0.5:
        msg = f"{highlight} plays as an average park for hard contact"
    elif hv.height:
        msg = f"{highlight} shifts hard-hit rate by about {hv['median'][0]:+.1f} points"
    else:
        msg = "Triple-A parks differ in how much hard contact they produce"
    _title(
        fig,
        ax,
        t,
        msg,
        f"Triple-A park effects on hard-hit rate, 2025-26; parks range {span} (80% interval)",
    )
    _finish(fig)
    return fig


# --- 7. reliability ---


def reliability(df: pl.DataFrame, t: Theme) -> Figure:
    """df: label, level ('aaa'/'mlb'), stabilize_pa."""
    labels = df.filter(pl.col("level") == "mlb").sort("stabilize_pa")["label"].to_list()
    y = np.arange(len(labels))
    fig, ax = _frame(t, height=3.6)
    for level, color, mk, name, dy in (
        ("aaa", t.aaa, "s", "Triple-A", 0.12),
        ("mlb", t.mlb, "o", "MLB", -0.12),
    ):
        sub = df.filter(pl.col("level") == level)
        vals = [sub.filter(pl.col("label") == lb)["stabilize_pa"][0] for lb in labels]
        ax.hlines(y + dy, 0, vals, color=color, linewidth=2)
        ax.plot(vals, y + dy, mk, ms=MARKER, color=color, mec=t.surface, mew=1.5, label=name)
    ax.set_yticks(y, labels)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, None)
    ax.set_xlabel(
        "Plate appearances until the skill is half signal, half noise", color=t.ink2, fontsize=9
    )
    mlb = df.filter(pl.col("level") == "mlb").sort("stabilize_pa")
    fast, slow = mlb.row(0, named=True), mlb.row(-1, named=True)
    ratio = slow["stabilize_pa"] / fast["stabilize_pa"]
    _title(
        fig,
        ax,
        t,
        f"{fast['label']} shows who a hitter is fastest; {slow['label'].lower()} takes "
        f"{ratio:.1f}x as long",
        "Split-half reliability, 2023-26 hitter-seasons (MLB shown for the ratio)",
    )
    _legend(ax, t, loc="lower right")
    _finish(fig)
    return fig


def save_both(make: Callable[[Theme], Figure], out: Path, name: str) -> list[Path]:
    """Render every theme: name.png (light, README), name-dark.png, name-site.png (website)."""
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for theme, suffix in THEMES.items():
        with matplotlib.rc_context({"font.family": list(theme.font)}):
            fig = make(theme)
            path = out / f"{name}{suffix}.png"
            fig.savefig(path, facecolor=fig.get_facecolor())
        plt.close(fig)
        paths.append(path)
    return paths
