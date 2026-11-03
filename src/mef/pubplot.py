"""Publication plotting style for energy-economics papers (MEF project)."""

import matplotlib as mpl
import matplotlib.pyplot as plt
from pathlib import Path

# Okabe–Ito (colour-blind safe)
OI = {
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "pink": "#CC79A7",
    "black": "#000000",
}
GREY = {"dark": "#4D4D4D", "mid": "#8C8C8C", "light": "#D9D9D9"}

# Holland et al. (PNAS 2022) palette
HOLLAND = {
    # Core series
    "marginal": "#0404FC",  # Vibrant Pure Blue (Marginal CO2 Emissions)
    "marginal_ci": "#ACACFC",  # Soft Periwinkle Blue (95% CI fill, alpha=0.25)
    "average": "#048404",  # Deep Foliage Green (Average CO2 Emissions)
    "damages": "#FC8404",  # Vibrant Tangerine Orange (Marginal Damages / Fuel shocks)
    # Fuels (Fig. 4)
    "coal": "#000000",  # Crisp Solid Black (Coal; marker='D')
    "coal_ci": "#8C8C8C",  # Neutral Grey CI band
    "gas": "#940484",  # Deep Orchid / Magenta (Gas; marker='s')
    "gas_ci": "#E8A4E4",  # Soft Orchid Pink CI band
    # Regional Interconnections (Fig. 3)
    "east": "#A4343C",  # Deep Crimson / Burgundy (East Interconnection)
    "ercot": "#447424",  # Forest Olive Green (ERCOT / Texas)
    "west": "#044474",  # Deep Slate Navy Blue (West Interconnection)
    "us_total": "#000000",  # Solid Black (National Aggregate)
    # Temporal & Period Cohorts (Fig. 5, Fig. 6)
    "early_period": "#B4B4FC",  # Soft Periwinkle / Pastel Slate (Pre-break / 2010-11)
    "late_period": "#FCB4B4",  # Soft Peach / Salmon Coral (Post-break / 2018-19)
    "early_sage": "#A4DCB4",  # Alternative pastel sage green
    # System Context & Demand (Fig. 2)
    "load_fill": "#FCC4C4",  # Pale Salmon Peach (Underlying load area fill)
    "load_edge": "#E08080",  # Muted Coral Edge
    # Scenario Bars (Fig. 8)
    "displaced": "#044474",  # Deep Navy
    "dec_avg": "#447424",  # Forest Green
    "const_avg": "#5C8C84",  # Slate Teal / Sage
    "const_marg": "#A4343C",  # Crimson Red
    "inc_marg": "#FC7C04",  # Bright Orange
}


# Fixed semantic colours: one meaning = one colour, in every figure
REGIME = {"High": HOLLAND["const_marg"], "Low": HOLLAND["west"]}      # crimson / navy (both Holland)
# Generation-mix areas in the palette of the EIA Annual Energy Outlook (gas blue, renewables green, nuclear maroon, coal grey)
MIX_COLORS = {
    "Coal": "#8B8B8B",
    "Nuclear": "#9E323F",
    "Hydro": "#3F6F23",
    "Wind": "#5D9731",
    "Solar": "#A6CB78",
    "Oil": "#3A3A3A",
    "Other": "#D9D9D9",
    "Gas": "#0196D8",
}
MODEL = {
    "MS-High": REGIME["High"],
    "MS-Low": REGIME["Low"],
    "Expected": OI["black"],
    "Average": HOLLAND["average"],   # AEF: Holland green, dashed
    "ARX": OI["sky"],
    "US-FE": OI["orange"],
    "OLS": OI["orange"],
    "ARIMA": OI["pink"],
    "Hawkes": GREY["mid"],
}
GAS_GROUP = {"cheap": HOLLAND["const_avg"], "expensive": HOLLAND["damages"]}   # slate teal / tangerine: not the regime hues

# Exact physical journal widths: 1 mm = 1 / 25.4 inches (Allan Chain rule)
ONE_MM = 1.0 / 25.4
WIDTH_MM = {"single": 85.0, "onehalf": 114.0, "double": 178.0,
            "text": 160.0}   # 	extwidth of the manuscript (A4, 2.5 cm margins): included at scale 1
WIDTH = {k: v * ONE_MM for k, v in WIDTH_MM.items()}


def set_style(palette="holland", use_latex=False):
    """Set publication-grade matplotlib style adhering to Allan Chain and Kastellec guidelines."""
    plt.style.use("seaborn-v0_8-white")
    colors = list(HOLLAND.values()) if palette == "holland" else list(OI.values())
    rc = {
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "mathtext.fontset": "stixsans",
        "font.size": 8.0,
        "axes.labelsize": 8.5,
        "axes.titlesize": 9.0,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "axes.edgecolor": "black",
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.4,
        "axes.axisbelow": True,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.minor.visible": True,
        "ytick.minor.visible": True,
        "xtick.minor.size": 1.8,
        "ytick.minor.size": 1.8,
        "xtick.minor.width": 0.5,
        "ytick.minor.width": 0.5,
        "lines.linewidth": 1.1,
        "lines.markersize": 4.0,
        "patch.linewidth": 0.7,
        "legend.frameon": False,
        "legend.handlelength": 1.8,
        "legend.handletextpad": 0.5,
        "axes.prop_cycle": plt.cycler("color", colors),
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    }
    if use_latex:
        rc.update(
            {
                "text.usetex": True,
                "text.latex.preamble": r"\usepackage{amsmath}\usepackage{helvet}\usepackage{sansmath}\sansmath",
            }
        )
    mpl.rcParams.update(rc)


def figure(width="double", ratio=0.5, nrows=1, ncols=1, **kw):
    w = WIDTH.get(width, width)
    # Default to constrained layout for automatic journal spacing
    kw.setdefault("layout", "constrained")
    return plt.subplots(nrows, ncols, figsize=(w, w * ratio), **kw)


def panel_labels(axes, start="a", x=-0.12, y=1.04):
    for i, ax in enumerate(getattr(axes, "flat", [axes])):
        ax.text(
            x,
            y,
            f"({chr(ord(start) + i)})",
            transform=ax.transAxes,
            fontweight="bold",
            va="bottom",
            ha="left",
            fontsize=8.5,
        )


def ci_band(ax, x, lo, hi, color, alpha=0.22):
    ax.fill_between(x, lo, hi, color=color, alpha=alpha, lw=0)


def save(fig, name, outdir="econometrics_fig", formats=("pdf", "svg", "eps"), exact=True):
    """exact=True keeps the drawn size (no tight cropping), so the file width equals the design width."""
    import time

    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    for f in formats:
        for attempt in range(8):                  # Windows: an indexer, antivirus or viewer can lock a file for a moment
            try:
                fig.savefig(out / f"{name}.{f}", bbox_inches=None if exact else "tight")
                break
            except OSError:
                if attempt == 7:
                    raise
                time.sleep(1.5)
    return [str(out / f"{name}.{f}") for f in formats]


def tercile_shade(col, strength=0.16):
    """The opaque pale shade used by tercile_bands for a colour (colour mixed with white)."""
    from matplotlib.colors import to_rgb

    return tuple(1 - strength * (1 - c) for c in to_rgb(col))


def tercile_bands(ax, dates, z, q1, q2, strength=0.16):
    """Shade the days in the lowest (cheap gas) and highest (expensive gas) third of z, as used for Fig. 7
    and the application. z is a daily series aligned with dates. The shades are opaque (the colour mixed with
    white), because the PostScript backend does not support transparency."""
    import numpy as np

    z = np.asarray(z, dtype=float)
    for mask, col in ((z <= q1, GAS_GROUP["cheap"]), (z >= q2, GAS_GROUP["expensive"])):
        pale = tercile_shade(col, strength)
        edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
        for a, b in zip(edges[::2], edges[1::2]):
            ax.axvspan(dates[a], dates[min(b, len(dates) - 1)], color=pale, lw=0, zorder=0)


def spread(ys, gap):
    """Positions for direct labels at the end of lines: keeps the order, enforces a minimum vertical gap, and
    re-centres the group on the original values (so labels stay near their lines)."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    out = list(ys)
    for a in range(1, len(order)):
        i, j = order[a - 1], order[a]
        if out[j] - out[i] < gap:
            out[j] = out[i] + gap
    shift = (sum(out) - sum(ys)) / len(ys)
    return [o - shift for o in out]


def bound_labels(ax, bounds, left_ys, right_ys, fontsize=7.5, text_h=0.08):
    """Dotted reference lines with their names. Each name goes on the side (left/right) and face (above, below or, when
    neither has room, on the line over a white box) that stays clear of the plotted series. `bounds` is [(value, name)];
    `left_ys` / `right_ys` hold the y values of everything drawn in the left / right third of the axes (the other bound
    included). text_h is the label height as a share of the y range."""
    import numpy as np

    y0, y1 = ax.get_ylim()
    h = text_h * (y1 - y0)
    for value, name in bounds:
        ax.axhline(value, color=GREY["mid"], ls=":", lw=0.8, zorder=0)
        others_all = {side: np.asarray([y for y in ys if abs(y - value) > 1e-9], dtype=float)     # not the line itself
                      for side, ys in (("right", right_ys), ("left", left_ys))}
        best = None
        for side in ("right", "left"):
            others = others_all[side]
            for face in ("above", "below", "on"):
                c = {"above": value + h / 2, "below": value - h / 2, "on": value}[face]
                clear = float(np.min(np.abs(others - c))) if len(others) else np.inf
                if c - h / 2 < y0 or c + h / 2 > y1:
                    clear = -np.inf                                  # would leave the axes
                elif face == "on":
                    clear -= 0.25 * h                                # only when above and below are both worse
                score = (clear, side == "right", face == "above")    # ties: right side, above the line
                if best is None or score > best[0]:
                    best = (score, side, face)
        _, side, face = best
        kw = dict(ha=side, color=GREY["dark"], fontsize=fontsize)
        if face == "on":
            kw.update(va="center", bbox=dict(fc="white", ec="none", pad=0.6))
        else:
            kw.update(va="bottom" if face == "above" else "top")
        ax.annotate(name, (1.0 if side == "right" else 0.0, value), xycoords=("axes fraction", "data"),
                    xytext=(-2 if side == "right" else 2, {"above": 2, "below": -2, "on": 0}[face]),
                    textcoords="offset points", **kw)
