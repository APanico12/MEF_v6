"""07_isos_and_tvtp - full-sample MSI-ARX (constant and TVTP) for PJM, MISO, ERCO and the CISO placebo,
and Figure Differentzones.

Same design as US48 (ECM form, lags 1, 2, 24, seasonal dummies, oil and renewables as controls).
The TVTP driver is the lagged ln Henry Hub price (mef.data.tvtp_driver); regional fuel prices are not in the data.
Figure: (a)-(d) weekly generation mix; (e)-(h) annual expected MEF with the regime MEFs, the
physical bounds and the AEF.
"""
import json
import warnings

import joblib
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from mef.data import ROOT, tvtp_driver, load_config, load_region
from mef.identity import bounds, coal_share
from mef.msarx import MSARX, Params, build_design, fit_linear
from mef import pubplot as pp
from mef.plotting import save_figure

warnings.simplefilter("ignore", RuntimeWarning)
ISOS = ["PJM", "MISO", "ERCO", "CISO"]
REG_COLORS = {0: pp.REGIME["Low"], 1: pp.REGIME["High"]}
MIX = [("gen_coal", "Coal"), ("gen_nuclear", "Nuclear"), ("gen_hydro", "Hydro"), ("gen_wind", "Wind"),
       ("gen_solar", "Solar"), ("gen_oil", "Oil"), ("other", "Other"), ("gen_gas", "Gas")]      # bottom to top


def fit_iso(region, cfg):
    df = load_region(region, cfg)
    lo, hi = bounds(df)
    des = build_design(df, form="ecm", z=tvtp_driver(df, cfg))
    fit = dict(bounds=(lo, hi), n_starts=cfg["model"]["search_reps"], short_iter=60, n_best=6, em_iter=500, seed=1)
    lin = fit_linear(des)
    msi = MSARX(des).fit(**fit, verbose=False)
    p = msi.params
    tv0 = Params(p.b, p.c, p.sigma2, tv=np.column_stack([np.log(np.diag(p.P) / (1 - np.diag(p.P))), np.zeros(2)]))
    tvtp = MSARX(des, tvtp=True).fit(**fit, extra_starts=[tv0], verbose=False)
    print(f"\n=== {region}: bounds [{lo:.3f}, {hi:.3f}]  linear MEF {lin['params']['dG']:.4f}")
    print(msi.summary(lo, hi))
    print(tvtp.summary(lo, hi))
    dest = ROOT / "output" / "models"
    dest.mkdir(parents=True, exist_ok=True)
    joblib.dump(msi.to_dict(), dest / f"{region}_msi.joblib")
    joblib.dump(tvtp.to_dict(), dest / f"{region}_msi_tvtp.joblib")
    lr_tv = 2 * (tvtp.llf - msi.llf)
    t = tvtp.table().set_index("param")
    return df, {
        "region": region, "theta_gas": lo, "theta_coal": hi, "linear_mef": float(lin["params"]["dG"]),
        "linear_llf": lin["llf"], "msi_llf": msi.llf, "LR_msi_vs_linear": 2 * (msi.llf - lin["llf"]),
        "mef": msi.mef.tolist(), "mef_se": msi.mef_se().tolist(), "s_k": coal_share(msi.mef, lo, hi).tolist(),
        "in_bounds": msi.check_bounds(lo, hi), "duration": msi.expected_duration().tolist(),
        "share": msi.smoothed.mean().tolist(), "rcm": msi.rcm(),
        "tvtp_llf": tvtp.llf, "LR_tvtp": lr_tv, "p_tvtp": float(stats.chi2.sf(lr_tv, 2)),
        "tvtp_mef": tvtp.mef.tolist(), "tvtp_d": tvtp.params.tv[:, 1].tolist(),
        "tvtp_d_se": [t.loc["tv_d[0]", "se_robust"], t.loc["tv_d[1]", "se_robust"]],
    }, msi.to_dict()


def annual(df, m):
    xi = m["smoothed"]
    rows = []
    for y, g in xi.groupby(df.loc[xi.index, "year"].to_numpy()):
        w = g.mean().to_numpy()
        se = np.sqrt(w @ m["mef_cov"] @ w)
        sub = df[df["year"] == y]
        rows.append({"year": y, "mef": w @ m["mef"], "se": se, "coal_share_hours": w[1],
                     "aef": sub["emissions"].sum() / sub["net_gen"].sum()})
    return pd.DataFrame(rows)


PLOT_ORDER = ["MISO", "PJM", "ERCO", "CISO"]   # by coal share of the marginal response, descending; the placebo last


def fig_differentzones(data):
    """(a)-(d) weekly generation mix by fuel, (e)-(h) annual expected MEF, regime MEFs and AEF, for the four ISOs ordered
    by the coal share of their marginal response. One legend under the figure names the fuels and the MEF series."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    n = len(PLOT_ORDER)
    fig = plt.figure(figsize=(pp.WIDTH["text"], pp.WIDTH["text"] * 0.60), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.02, wspace=0.03)
    gs = fig.add_gridspec(4, n, height_ratios=[1, 0.14, 1, 0.14])
    axes = np.array([[fig.add_subplot(gs[2 * r, c]) for c in range(n)] for r in range(2)])
    for i, region in enumerate(PLOT_ORDER):
        df, res, m, ann = data[region]
        # (a)-(d) generation mix, coal at the bottom and gas on top
        ax = axes[0, i]
        mix = df.assign(other=df["gen_other"] + df["gen_geothermal"])
        wk = mix[[c for c, _ in MIX]].clip(lower=0).resample("W").mean() / 1e3
        ax.stackplot(wk.index, *[wk[c] for c, _ in MIX], colors=[pp.MIX_COLORS[lab] for _, lab in MIX], lw=0)
        ax.set_xlim(wk.index.min(), wk.index.max())
        ax.xaxis.set_major_locator(mdates.YearLocator(2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.xaxis.set_minor_locator(mdates.YearLocator())
        if i == 0:
            ax.set_ylabel("Generation (GWh/h)")
        # (e)-(h) MEFs
        ax = axes[1, i]
        for k in (0, 1):
            ax.axhline(m["mef"][k], color=REG_COLORS[k], lw=1.2, ls="-")
        ax.errorbar(ann["year"], ann["mef"], yerr=1.96 * ann["se"], color=pp.OI["black"], marker="o", ms=3.5, lw=1.1, capsize=2)
        ax.plot(ann["year"], ann["aef"], color=pp.MODEL["Average"], ls="--", marker="v", ms=3.5, lw=1.1)
        ax.set_ylim(0.1, 0.8)
        ax.set_xticks(ann["year"][::2])
        ax.tick_params(axis="x", which="minor", bottom=False)
        ax.set_xlabel("Year")
        if i == 0:
            ax.set_ylabel("Fossil MEF (t CO$_2$/MWh)")
        else:
            ax.tick_params(labelleft=False)               # same 0.1-0.8 scale in every MEF panel: the room goes to the x axis
    label = {"ERCO": "ERCOT", "CISO": "CAISO (benchmark)"}
    for i, region in enumerate(PLOT_ORDER):
        for row in (0, 1):
            axes[row, i].text(0.0, 1.04, f"({chr(97 + 4 * row + i)}) " + label.get(region, region), transform=axes[row, i].transAxes,
                              va="bottom", ha="left", fontsize=8.5, fontweight="bold")
    # mix legend under the mix panels, MEF legend under the MEF panels
    legm = fig.add_subplot(gs[1, :]); legm.axis("off")
    fuels = [Patch(fc=pp.MIX_COLORS[lab], ec="none", label=lab) for _, lab in MIX]
    legm.legend(handles=fuels, loc="center", ncol=len(fuels), frameon=False, fontsize=8.5, handlelength=2.0, handleheight=0.8,
                columnspacing=1.2)
    lege = fig.add_subplot(gs[3, :]); lege.axis("off")
    series = [Line2D([], [], color=REG_COLORS[1], lw=1.2, label="High-MEF regime"),
              Line2D([], [], color=REG_COLORS[0], lw=1.2, label="Low-MEF regime"),
              Line2D([], [], color=pp.OI["black"], lw=1.1, marker="o", ms=3.5, label="Expected fossil MEF"),
              Line2D([], [], color=pp.MODEL["Average"], lw=1.1, ls="--", marker="v", ms=3.5, label="Average (AEF)")]
    lege.legend(handles=series, loc="center", ncol=len(series), frameon=False, fontsize=8.5, handlelength=2.2, columnspacing=1.4)
    return fig


def main(figures_only=False):
    cfg = load_config()
    pp.set_style()
    data, rows = {}, []
    if figures_only:
        saved = {r["region"]: r for r in json.loads((ROOT / cfg["paths"]["output"] / "tables" / "iso_models.json").read_text())}
        for region in ISOS:
            df = load_region(region, cfg)
            m = joblib.load(ROOT / "output" / "models" / f"{region}_msi_tvtp.joblib")      # main model
            data[region] = (df, saved[region], m, annual(df, m))
        pd.concat({r: data[r][3] for r in ISOS}, names=["region"]).to_csv(
            ROOT / cfg["paths"]["output"] / "tables" / "iso_annual_expected_mef.csv")
        fig = fig_differentzones(data)
        save_figure(fig, "Differentzones")
        return
    for region in ISOS:
        df, res, _ = fit_iso(region, cfg)
        m = joblib.load(ROOT / "output" / "models" / f"{region}_msi_tvtp.joblib")      # main model for figure
        data[region] = (df, res, m, annual(df, m))
        rows.append(res)
    tables = ROOT / cfg["paths"]["output"] / "tables"
    pd.DataFrame(rows).to_csv(tables / "iso_models.csv", index=False)
    (tables / "iso_models.json").write_text(json.dumps(rows, indent=2, default=float))
    pd.concat({r: data[r][3] for r in ISOS}, names=["region"]).to_csv(tables / "iso_annual_expected_mef.csv")
    fig = fig_differentzones(data)
    save_figure(fig, "Differentzones")
    plt.close(fig)


if __name__ == "__main__":
    import sys
    main(figures_only="--figures-only" in sys.argv)
