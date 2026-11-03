"""09_supplement - Online Supplement figures and tables from the saved v2 outputs (no re-estimation).

Figures (paper/SI_img/<Series>_{Res,ACF,PACF}_<year>.pdf, used by \\makeDashboard in SI.tex):
  Emissions, Generation (total net generation) and NetLoad: hourly series filtered for hour x month,
  day of week and trend (the v1 filter), with ACF and PACF to lag 100;
  MSM: residuals of the full-sample MSI-ARX (smoothed-probability weighted), ACF and PACF.
Tables (output/tables/si/*.tex): seasonal summary (S1), Ljung-Box of the MSI-ARX residuals, coefficients of the main
model with robust and conventional s.e., hour-of-day expected MEF, break-robust unit roots, ISO gas-price transition tests.
"""
import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import acf, pacf

from mef import pubplot as pp
from mef.data import ROOT, load_config, load_region
from mef.msarx import MSARX, build_design
from mef.unitroot import filtered_hourly

SI_W = 51 * pp.ONE_MM      # 0.32 of the 160 mm text width: the subfigures are included at scale 1
SEASONS = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
           6: "Summer", 7: "Summer", 8: "Summer", 9: "Autumn", 10: "Autumn", 11: "Autumn"}


# ----------------------------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------------------------
def _series_fig(x, index, ylabel):
    fig, ax = pp.figure(SI_W, 0.75)
    ax.plot(index, x, color=pp.OI["black"], lw=0.2, rasterized=True)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", labelrotation=30)
    for lab in ax.get_xticklabels():
        lab.set_ha("right")
    return fig


def _corr_fig(vals, n, ylabel):
    fig, ax = pp.figure(SI_W, 0.75)
    lags = np.arange(1, len(vals))
    ax.vlines(lags, 0, vals[1:], color=pp.OI["black"], lw=0.6)
    band = 1.96 / np.sqrt(n)
    pp.ci_band(ax, [0, lags[-1] + 1], [-band, -band], [band, band], pp.GREY["mid"], alpha=0.3)
    for v in (-band, band):                                  # +-1.96/sqrt(T): dashed so that it also shows in greyscale
        ax.axhline(v, color=pp.GREY["dark"], ls="--", lw=0.7, zorder=3)
    ax.axhline(0, color=pp.OI["black"], lw=0.5)
    ax.set_xlim(0, lags[-1] + 1)
    ax.set_xlabel("Lag (hours)")
    ax.set_ylabel(ylabel)
    return fig


def dashboard(name, x, index, year, ylabel, outdir, nlags=100):
    for kind, fig in [("Res", _series_fig(x, index, ylabel)),
                      ("ACF", _corr_fig(acf(x, nlags=nlags, fft=True), len(x), "ACF")),
                      ("PACF", _corr_fig(pacf(x, nlags=nlags, method="ywm"), len(x), "PACF"))]:
        pp.save(fig, f"{name}_{kind}_{year}", outdir=outdir, formats=("pdf",))
        plt.close(fig)


def msm_residuals(df, m):
    """Smoothed-probability weighted residuals of the saved full-sample MSI-ARX."""
    des = build_design(df, form="ecm")
    model = MSARX(des, k=m["k"])
    p = model.unpack(m["vector"])
    e = model.residuals(p)
    return pd.Series((m["smoothed"].to_numpy().T * e).sum(0), index=des.index)


# ----------------------------------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------------------------------
def seasonal_table(df):
    d = df.assign(season=df["month"].map(SEASONS),
                  sy=np.where(df["month"] == 12, df["year"], np.where(df["month"] <= 2, df["year"] - 1, df["year"])))
    lines = [r"\begin{tabular}{lrrrrrrrr}", r"\toprule",
             r"& \multicolumn{4}{c}{\textbf{Hourly Emissions (t CO$_2$/h)}} & \multicolumn{4}{c}{\textbf{Hourly Generation (MWh/h)}} \\",
             r"\cmidrule(lr){2-5} \cmidrule(lr){6-9}",
             r"\textbf{Season} & \textbf{Mean} & \textbf{Std} & \textbf{Min} & \textbf{Max} & \textbf{Mean} & \textbf{Std} & \textbf{Min} & \textbf{Max} \\",
             r"\midrule"]
    for season in ["Spring", "Summer", "Autumn", "Winter"]:
        lines.append(rf"\multicolumn{{9}}{{l}}{{\textit{{{season}}}}} \\")
        g = d[d["season"] == season]
        for sy, h in g.groupby("sy"):
            if season == "Winter" and (h["month"].nunique() < 3):
                continue                                    # incomplete winters (Jan-Feb 2019, Dec 2025)
            lab = f"{sy}/{str(sy + 1)[2:]}" if season == "Winter" else str(sy)
            e, q = h["emissions"], h["net_gen"]
            lines.append(f"{lab} & {e.mean():,.0f} & {e.std():,.0f} & {e.min():,.0f} & {e.max():,.0f} & "
                         f"{q.mean():,.0f} & {q.std():,.0f} & {q.min():,.0f} & {q.max():,.0f} \\\\")
        lines.append(r"\addlinespace")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    return "\n".join(lines) + "\n"


def coef_table(models, names_keep=("const", "dG", "y_l", "G_l", "gen_", "log_sigma2", "eta", "tv_")):
    """Non-dummy coefficients of several models, with robust (and conventional) s.e."""
    blocks = []
    for label, path in models.items():
        t = pd.read_csv(path)
        t = t[t["param"].str.startswith(names_keep)]
        blocks.append(t.assign(model=label))
    t = pd.concat(blocks)
    # a tabular (numbered table float in the SI) while it fits on a page; a longtable only for several models
    env = "longtable" if len(t) > 40 else "tabular"
    lines = [rf"\begin{{{env}}}{{llrrr}}", r"\toprule", r"Model & Parameter & Estimate & Robust s.e. & Conv.\ s.e. \\",
             r"\midrule"] + ([r"\endhead"] if env == "longtable" else [])
    for label, g in t.groupby("model", sort=False):
        for i, (_, r) in enumerate(g.iterrows()):
            name = r["param"].replace("_", r"\_")
            lines.append(f"{label if i == 0 else ''} & \\texttt{{{name}}} & {r['value']:.4f} & {r['se_robust']:.4f} & {r['se_conv']:.4f} \\\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(rf"\end{{{env}}}")
    return "\n".join(lines) + "\n"


REGION_MAIN = {"MISO": ("msi_tvtp", "MSI-ARX TVTP"), "PJM": ("msi_tvtp", "MSI-ARX TVTP"),
               "ERCO": ("msi_tvtp", "MSI-ARX TVTP"), "CISO": ("msi", "MSI-ARX")}   # CAISO's main model: constant transitions


def regional_coef_tables(tables, si):
    """The main model's coefficients for each ISO, in the format of the national table (tables/<R>_coefficients.tex)."""
    for r, (name, label) in REGION_MAIN.items():
        m = joblib.load(ROOT / "output" / "models" / f"{r}_{name}.joblib")
        p = pd.DataFrame({"param": m["names"], "value": m["vector"], "se_robust": m["se_robust"], "se_conv": m["se_conv"]})
        csv = tables / f"{r}_{name}_params.csv"
        p.to_csv(csv, index=False)
        (si / f"{r}_coefficients.tex").write_text(coef_table({label: csv}))


def simple_table(df, fmt, header):
    cols = list(fmt)
    lines = [r"\begin{tabular}{" + "l" + "r" * (len(cols) - 1) + "}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    for _, r in df.iterrows():
        lines.append(" & ".join(fmt[c].format(r[c]) for c in cols) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def main(tables_only=False):
    cfg = load_config()
    pp.set_style()
    tables = ROOT / cfg["paths"]["output"] / "tables"
    si = tables / "si"
    si.mkdir(parents=True, exist_ok=True)
    img = ROOT / "paper" / "SI_img"
    us = load_region("US48", cfg)

    # dashboards
    if not tables_only:
        for year, g in us.groupby("year"):
            dashboard("Emissions", filtered_hourly(g), g.index, year, "Emissions (kt CO$_2$/h)", img)
            gg = g.assign(emissions=g["net_gen"])
            dashboard("Generation", filtered_hourly(gg), g.index, year, "Generation (GWh/h)", img)
            gn = g.assign(emissions=g["net_load"])
            dashboard("NetLoad", filtered_hourly(gn), g.index, year, "Net load (GWh/h)", img)
    m = joblib.load(ROOT / "output" / "models" / "US48_msi_tvtp.joblib")      # main model
    res = msm_residuals(us, m)
    lb = []
    for year, r in res.groupby(us.loc[res.index, "year"].to_numpy()):
        if not tables_only:
            dashboard("MSM", r.to_numpy(), r.index, year, "MSI-ARX residual (kt/h)", img)
        q = acorr_ljungbox(r.to_numpy(), lags=[24, 168])
        lb.append({"year": year, "LB24": q["lb_stat"].iloc[0], "p24": q["lb_pvalue"].iloc[0],
                   "LB168": q["lb_stat"].iloc[1], "p168": q["lb_pvalue"].iloc[1]})
    lb = pd.DataFrame(lb)
    lb.to_csv(si / "msm_ljungbox.csv", index=False)
    (si / "msm_ljungbox.tex").write_text(simple_table(
        lb, {"year": "{:.0f}", "LB24": "{:,.1f}", "p24": "{:.3f}", "LB168": "{:,.1f}", "p168": "{:.3f}"},
        ["Year", "Q(24)", "$p$", "Q(168)", "$p$"]))

    # tables
    (si / "seasonal_summary.tex").write_text(seasonal_table(us))
    # the main model only; the constant-transition, MSIH and k = 3 coefficients are in the replication package
    (si / "coefficients.tex").write_text(coef_table({
        "MSI-ARX TVTP": tables / "us48_msi_tvtp_params.csv"}))
    regional_coef_tables(tables, si)
    hm = pd.read_csv(tables / "us48_hourly_mef.csv")
    hw = hm.pivot(index="hour", columns="group", values="mef").reset_index()
    hd = pd.read_csv(tables / "us48_hourly_mef_diff.csv").rename(columns={"Unnamed: 0": "hour"})
    hw = hw.merge(hd, left_on="hour", right_index=True) if "hour" not in hd else hw.merge(hd, on="hour")
    hw["hour"] = hw["hour"] + 1
    (si / "hourly_mef.tex").write_text(simple_table(
        hw[["hour", "cheap", "dear", "diff", "se"]],
        {"hour": "{:.0f}", "cheap": "{:.4f}", "dear": "{:.4f}", "diff": "{:+.4f}", "se": "{:.4f}"},
        ["Hour", "Cheap gas", "Expensive gas", "Difference", "s.e."]))
    # break-robust unit roots (from 03)
    ub = json.loads((tables / "unitroot_breaks.json").read_text())
    (si / "unitroot_breaks.tex").write_text("\n".join([
        r"\begin{tabular}{lrrrl}", r"\toprule", r"Test & Statistic & 5\% c.v. & Lags & Break dates \\", r"\midrule",
        f"Zivot--Andrews (level and trend) & {ub['ZA']:.2f} & {ub['ZA_cv5']:.2f} & {int(ub['ZA_lags'])} & -- \\\\",
        f"Lee--Strazicich (two breaks, model C) & {ub['LS']:.2f} & {ub['LS_cv_1_5_10'][1]:.2f} & {ub['LS_lags']} & "
        f"{ub['LS_breaks'][0]}, {ub['LS_breaks'][1]} \\\\",
        r"\bottomrule", r"\end{tabular}"]) + "\n")

    # ISO TVTP tests (from 07)
    iso = pd.DataFrame(json.loads((tables / "iso_models.json").read_text()))
    iso_tv = pd.DataFrame({"region": iso["region"].map(lambda r: {"ERCO": "ERCOT", "CISO": "CAISO"}.get(r, r)), "lr": iso["LR_tvtp"],
                           "d_low": [f"{d[0]:.3f} ({s[0]:.3f})" for d, s in zip(iso["tvtp_d"], iso["tvtp_d_se"])],
                           "d_high": [f"{d[1]:.3f} ({s[1]:.3f})" for d, s in zip(iso["tvtp_d"], iso["tvtp_d_se"])]})
    (si / "iso_tvtp.tex").write_text(simple_table(
        iso_tv, {"region": "{}", "lr": "{:.1f}", "d_low": "{}", "d_high": "{}"},
        ["Region", "LR ($d_1=d_2=0$)", "$d$ Low-MEF (s.e.)", "$d$ High-MEF (s.e.)"]))
    print("SI figures in", img, "; tables in", si)


if __name__ == "__main__":
    import sys
    main(tables_only="--tables-only" in sys.argv)
