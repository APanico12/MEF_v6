"""03_descriptives_and_unit_roots - Table 1 (summary_us48_main), the figures hourly_gen and gas_price_driver, and the
SI diagnostics table.

gas_price_driver: the TVTP driver, the Henry Hub price on the previous trading day, with the terciles that define cheap
and expensive gas. With gas-price-driven transition probabilities no break date is imposed, and the application splits
hours by the level of the gas price, not by a date.
Usage: python scripts/03_descriptives_and_unit_roots.py [--fuel-figure-only | --summary-only]
(--summary-only writes summary_us48_main.tex, summary_us48.csv and fuel_price_summary.json, the numbers of Section 3.)
Table diagnostics: yearly ADF/PP/KPSS and (via R, as in v1) Tsay F, BDS and Pena-Rodriguez
tests on filtered hourly emissions; Zivot-Andrews and Lee-Strazicich tests on daily data (unitroot_breaks.json).
"""
import json
import subprocess

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mef.data import ROOT, load_config, load_henry_hub, load_region, tvtp_driver
from mef import pubplot as pp
from mef.plotting import save_figure
from mef.unitroot import daily_deseasonalised, filtered_hourly, lee_strazicich, yearly_tests, zivot_andrews

RSCRIPT = load_config().get("rscript", r"C:\Program Files\R\R-4.5.1\bin\Rscript.exe")

SUMMARY_VARS = {
    "emissions": "Emissions (t CO$_2$/h)",
    "net_gen": "Total generation (MWh/h)",
    "gen_fossil": "Fossil generation (MWh/h)",
    "gen_cg": "Coal + gas generation (MWh/h)",
    "net_load": "Net load (MWh/h)",
}
# v5 Section 3 (data): no load before the application, so the main-text table has no net-load row
SUMMARY_VARS_MAIN = {k: v for k, v in SUMMARY_VARS.items() if k != "net_load"}


def summary_table(df):
    t = df[list(SUMMARY_VARS)].agg(["count", "mean", "std", "min", "max"]).T
    t.index = [SUMMARY_VARS[c] for c in t.index]
    return t


def summary_latex(t):
    lines = [r"\begin{tabular}{lccccc}", r"\hline",
             r"\textbf{Variable} & \textbf{N} & \textbf{Mean} & \textbf{Std. Dev.} & \textbf{Min} & \textbf{Max} \\",
             r"\hline"]
    for name, r in t.iterrows():
        lines.append(f"{name} & {r['count']:,.0f} & {r['mean']:,.0f} & {r['std']:,.0f} & {r['min']:,.0f} & {r['max']:,.0f} \\\\")
    lines += [r"\hline", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def fuel_price_summary(cfg):
    """Section 3: range of the Henry Hub spot price (daily) over the sample, with the dates of the extremes."""
    gas = load_henry_hub(cfg)
    return {"hh_days": int(gas.size), "hh_min": float(gas.min()), "hh_min_date": str(gas.idxmin().date()),
            "hh_max": float(gas.max()), "hh_max_date": str(gas.idxmax().date()), "hh_median": float(gas.median())}


def fig_hourly_gen(df):
    """Fig. 1: hourly emissions (kt CO2/h) and fossil generation (GWh/h), US48. Emissions in crimson and generation in navy
    (the colours of Fig. 2); the hourly series as a light tint and the daily mean in the solid colour; a legend in each panel."""
    from matplotlib.lines import Line2D

    fig, (ax1, ax2) = pp.figure("text", 0.55, 2, 1, sharex=True)
    spec = ((ax1, "emissions", "Emissions (kt CO$_2$/h)", pp.REGIME["High"]),
            (ax2, "gen_fossil", "Fossil generation (GWh/h)", pp.REGIME["Low"]))
    for ax, col, lab, color in spec:
        x = df[col] / 1e3
        daily = x.resample("D").mean()
        ax.plot(df.index, x, color=color, alpha=0.22, lw=0.25, rasterized=True)
        ax.plot(daily.index, daily, color=color, lw=0.7)
        ax.set_ylabel(lab)
        ax.set_xlim(df.index.min(), df.index.max())
        ax.set_ylim(top=ax.get_ylim()[1] * 1.12)                       # headroom for the legend
        ax.legend(handles=[Line2D([], [], color=color, alpha=0.4, lw=1.4, label="Hourly"),
                           Line2D([], [], color=color, lw=1.4, label="Daily mean")],
                  loc="upper center", ncol=2, frameon=False, fontsize=8, handlelength=2.2, columnspacing=1.6)
    ax2.set_xlabel("Date")
    ax2.xaxis.set_major_locator(mdates.YearLocator())
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax2.xaxis.set_minor_locator(mdates.MonthLocator(bymonth=[4, 7, 10]))
    pp.panel_labels(np.array([ax1, ax2]), x=-0.08)
    fig.align_ylabels([ax1, ax2])
    return fig


def fig_gas_driver(cfg):
    """v5 Fig. 2: the TVTP driver, the Henry Hub price on the previous trading day, daily, on a log scale (the model uses
    z = ln Henry Hub), with the terciles that define cheap and expensive gas in the hour-of-day figure and the application."""
    df = load_region("US48", cfg)
    z = pd.Series(np.asarray(tvtp_driver(df, cfg), dtype=float), index=df.index)
    zd = z.groupby(pd.to_datetime(df["local_date"]).to_numpy()).first()
    q1, q2 = zd.quantile([1 / 3, 2 / 3])
    gd = np.exp(zd)
    fig, ax = pp.figure("text", 0.38, 1, 1)
    ax.set_yscale("log")
    pp.tercile_bands(ax, gd.index, gd.to_numpy(), np.exp(q1), np.exp(q2))
    ax.plot(gd.index, gd, color=pp.OI["black"], lw=0.8)
    ax.axhline(np.exp(q1), color=pp.GAS_GROUP["cheap"], ls=":", lw=0.9, zorder=1)
    ax.axhline(np.exp(q2), color=pp.GAS_GROUP["expensive"], ls=":", lw=0.9, zorder=1)
    ax.set_xlim(gd.index.min(), gd.index.max())
    ticks = [1.5, 2, 3, 5, 10, 20]
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set_ylim(1.1, 60)                                          # headroom for the legend
    ax.set_ylabel("Henry Hub, previous trading day" + chr(10) + r"(\$/MMBtu, log scale)")
    ax.set_xlabel("Date")
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(fc=pp.tercile_shade(pp.GAS_GROUP["cheap"]), ec=pp.GAS_GROUP["cheap"], lw=0.8,
                             label="Cheap gas"),
                       Patch(fc=pp.tercile_shade(pp.GAS_GROUP["expensive"]), ec=pp.GAS_GROUP["expensive"], lw=0.8,
                             label="Expensive gas")],
              loc="upper center", ncol=2, frameon=False, fontsize=8, handlelength=2.0, handleheight=0.8, columnspacing=2.0)
    return fig


def main(fuel_figure_only=False, summary_only=False):
    cfg = load_config()
    pp.set_style()
    if fuel_figure_only:          # v5: the gas-price driver only (the coal-cost and ratio figures are no longer drawn)
        fig = fig_gas_driver(cfg)
        save_figure(fig, "gas_price_driver")
        plt.close(fig)
        return
    tables = ROOT / cfg["paths"]["output"] / "tables"
    tables.mkdir(parents=True, exist_ok=True)

    # ---- Table 1 and Fig. 1 (US48) ----
    us = load_region("US48", cfg)
    t1 = summary_table(us)
    t1.to_csv(tables / "summary_us48.csv")
    t1_main = t1.loc[list(SUMMARY_VARS_MAIN.values())]
    (tables / "summary_us48_main.tex").write_text(summary_latex(t1_main))
    (tables / "fuel_price_summary.json").write_text(json.dumps(fuel_price_summary(cfg), indent=2))
    print(t1.round(0).to_string())
    if summary_only:              # the tables of Section 3 only; the figures and the diagnostics are not redrawn
        return
    fig = fig_hourly_gen(us)
    save_figure(fig, "hourly_gen")
    plt.close(fig)

    # ---- The TVTP driver (v5: gas price only) ----
    fig = fig_gas_driver(cfg)
    save_figure(fig, "gas_price_driver")
    plt.close(fig)

    # ---- Table diagnostics_summary (US48) ----
    diagnostics(us, tables)


def stars(p):
    return "^{***}" if p < 0.01 else "^{**}" if p < 0.05 else "^{*}" if p < 0.10 else ""


def diagnostics(us, tables):
    """Panel A: yearly ADF/PP/KPSS (Python); Panel B: Tsay F, BDS, PR (R, scripts/r/nonlinearity.R);
    break-robust unit-root tests (ZA, LS) on daily de-seasonalised emissions."""
    panel_a = yearly_tests(us)
    rin, rout = tables / "_nonlinearity_in.csv", tables / "_nonlinearity_out.csv"
    pd.concat([pd.DataFrame({"year": y, "y": filtered_hourly(g)}) for y, g in us.groupby("year")]).to_csv(rin, index=False)
    subprocess.run([RSCRIPT, str(ROOT / "scripts" / "r" / "nonlinearity.R"), str(rin), str(rout)], check=True)
    panel_b = pd.read_csv(rout)
    rin.unlink()
    rout.unlink()
    diag = panel_a.merge(panel_b, on="year")
    diag.to_csv(tables / "diagnostics.csv", index=False)

    d = daily_deseasonalised(us)
    za = zivot_andrews(d.to_numpy())
    ls = lee_strazicich(d.to_numpy(), model="C", trim=0.10, step=14)
    brk = {**{k: float(v) for k, v in za.items()},
           "LS": float(ls["LS"]), "LS_lags": int(ls["LS_lags"]), "LS_cv_1_5_10": list(ls["LS_cv"]),
           "LS_breaks": [str(d.index[int(b)].date()) for b in ls["LS_breaks"]], "LS_cv_lambda": list(ls["LS_cv_lambda"])}
    (tables / "unitroot_breaks.json").write_text(json.dumps(brk, indent=2))

    lines = [r"\begin{tabular}{lcccccc}", r"\hline",
             r"& \multicolumn{3}{c}{\textbf{Panel A: Stationarity}} & \multicolumn{3}{c}{\textbf{Panel B: Nonlinearity}} \\",
             r"\hline",
             r"\textbf{Year} & \textbf{ADF} & \textbf{PP} & \textbf{KPSS} & \textbf{Tsay's F} & \textbf{BDS} & \textbf{PR} \\",
             r"\hline"]
    for _, r in diag.iterrows():
        lines.append(f"{int(r['year'])} & {r['ADF']:.2f}${stars(r['ADF_p'])}$ & {r['PP']:.2f}${stars(r['PP_p'])}$ & "
                     f"{r['KPSS']:.3f}${stars(r['KPSS_p'])}$ & {r['tsay_F']:.2f}${stars(r['tsay_p'])}$ & "
                     f"{r['bds_m6']:.2f}${stars(r['bds_p'])}$ & {r['PR']:.2f}${stars(r['PR_p'])}$ \\\\")
    lines += [r"\hline", r"\end{tabular}"]
    (tables / "diagnostics.tex").write_text("\n".join(lines) + "\n")
    print(diag.round(3).to_string(index=False))
    print(json.dumps(brk, indent=2))


if __name__ == "__main__":
    import sys
    main(fuel_figure_only="--fuel-figure-only" in sys.argv, summary_only="--summary-only" in sys.argv)
