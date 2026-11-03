"""05_msarx_us48 - full-sample MSI-ARX for US48, its variants, and the regime figures.

Models (all on the same 61,320 hours; MEF = regime slope on the hourly change in coal+gas generation):
  linear     one-regime ARX (OLS = ML)
  msi        baseline: k = 2, constant transitions, common variance
  msi_tvtp   k = 2, p_jj,t = logistic(c_j + d_j z_{t-1}), z = ln Henry Hub (mef.data.tvtp_driver); LR test of d = 0
  msi_k3     k = 3 (number-of-regimes comparison)
  msi_k3_tvtp k = 3 with multinomial-logit transitions on z (Table 5)
  msih       k = 2 with regime-specific variance (SI robustness)
  levels, v1 alternative forms of the observation equation (SI: why the ECM form)
Outputs: output/models/US48_<name>.joblib, output/tables/us48_*.csv|json, figures Regime_MSM and Hourly_mef.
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
from mef.identity import bounds, coal_share, marginal_fuel
from mef.msarx import MSARX, Params, build_design, fit_linear
from mef import pubplot as pp
from mef.plotting import save_figure

warnings.simplefilter("ignore", RuntimeWarning)
REGION = "US48"
REG_COLORS = {0: pp.REGIME["Low"], 1: pp.REGIME["High"]}  # Low-MEF, High-MEF


def fit_all(df, lo, hi, cfg):
    z = tvtp_driver(df, cfg)
    des = build_design(df, form="ecm", z=z)
    fit = dict(bounds=(lo, hi), n_starts=cfg["model"]["search_reps"], short_iter=60, n_best=6, em_iter=500, seed=1)
    out = {"linear": fit_linear(des)}
    print(f"linear: llf {out['linear']['llf']:.2f}  MEF {out['linear']['params'][des.slope]:.4f}")

    msi = MSARX(des).fit(**fit)
    print(msi.summary(lo, hi))
    p = msi.params
    tv0 = Params(p.b, p.c, p.sigma2, tv=np.column_stack([np.log(np.diag(p.P) / (1 - np.diag(p.P))), np.zeros(2)]))
    tvtp = MSARX(des, tvtp=True).fit(**fit, extra_starts=[tv0])
    print(tvtp.summary(lo, hi))
    k3 = MSARX(des, k=3).fit(**fit)
    print(k3.summary(lo, hi))
    q = k3.params                                    # also start the k = 3 TVTP at the constant-transition solution
    tv3 = np.zeros((3, 2, 2))
    for j in range(3):
        tv3[j, :, 0] = [np.log(q.P[i, j] / q.P[j, j]) for i in range(3) if i != j]
    k3_tvtp = MSARX(des, k=3, tvtp=True).fit(**fit, extra_starts=[Params(q.b, q.c, q.sigma2, tv=tv3)])
    print(k3_tvtp.summary(lo, hi))
    msih = MSARX(des, switching_variance=True).fit(**fit)
    print(msih.summary(lo, hi))
    alt = {}
    for form in ["levels", "v1"]:
        alt[form] = MSARX(build_design(df, form=form, z=z)).fit(**{**fit, "n_starts": 20})
        print(alt[form].summary(lo, hi))
    out.update({"msi": msi, "msi_tvtp": tvtp, "msi_k3": k3, "msi_k3_tvtp": k3_tvtp, "msih": msih, **alt})
    return out, des


def save_models(models):
    dest = ROOT / "output" / "models"
    dest.mkdir(parents=True, exist_ok=True)
    for name, r in models.items():
        if name != "linear":
            joblib.dump(r.to_dict(), dest / f"{REGION}_{name}.joblib")
    lin = models["linear"]
    joblib.dump({k: lin[k] for k in ["llf", "params", "sigma2", "n_params", "bic", "aic"]},
                dest / f"{REGION}_linear.joblib")


def model_table(models, lo, hi):
    rows = [{"model": "linear", "k": 1, "llf": models["linear"]["llf"], "n_params": models["linear"]["n_params"],
             "bic": models["linear"]["bic"], "mef": [models["linear"]["params"]["dG"]]}]
    for name, r in models.items():
        if name == "linear":
            continue
        rows.append({"model": name, "k": r.k, "llf": r.llf, "n_params": r.n_params, "bic": r.bic,
                     "mef": list(r.mef), "mef_se": list(r.mef_se()), "s_k": list(coal_share(r.mef, lo, hi)),
                     "duration_h": list(r.expected_duration()), "share": list(r.smoothed.mean()),
                     "sigma": list(np.sqrt(r.params.sigma2)), "rcm": r.rcm(),
                     "in_bounds": r.check_bounds(lo, hi)})
    return pd.DataFrame(rows)


def tvtp_summary(models):
    msi, tv = models["msi"], models["msi_tvtp"]
    lr = 2 * (tv.llf - msi.llf)
    z = tv.model.d.z
    zm, zs = z.mean(), z.std()
    t = tv.table().set_index("param")
    return {"c": tv.params.tv[:, 0].tolist(), "d": tv.params.tv[:, 1].tolist(),
            "d_se_robust": [t.loc["tv_d[0]", "se_robust"], t.loc["tv_d[1]", "se_robust"]],
            "LR_d0": lr, "p_value": float(stats.chi2.sf(lr, 2)),
            "z_mean": float(zm), "z_sd": float(zs),
            "duration_at_mean": tv.expected_duration(zm).tolist(),
            "duration_at_mean_minus_sd": tv.expected_duration(zm - zs).tolist(),
            "duration_at_mean_plus_sd": tv.expected_duration(zm + zs).tolist(),
            "coal_margin_share_at": {lab: _ergodic_share(tv, zz) for lab, zz in
                                     [("mean-sd", zm - zs), ("mean", zm), ("mean+sd", zm + zs)]}}


def k3_tvtp_summary(models):
    """k = 3 TVTP against k = 3 constant: LR of the 6 driver slopes, durations and long-run shares at z-bar +- sd."""
    k3, tv = models["msi_k3"], models["msi_k3_tvtp"]
    z = tv.model.d.z
    zm, zs = float(z.mean()), float(z.std())
    t = tv.table().set_index("param")
    lr = 2 * (tv.llf - k3.llf)
    slopes = [n for n in t.index if n.startswith("tv_d[")]
    at = [("mean-sd", zm - zs), ("mean", zm), ("mean+sd", zm + zs)]
    return {"llf": tv.llf, "bic": tv.bic, "n_params": tv.n_params, "mef": tv.mef.tolist(),
            "mef_se": tv.mef_se().tolist(), "LR_d0_vs_k3": lr, "p_value": float(stats.chi2.sf(lr, len(slopes))),
            "d": {n: [float(t.loc[n, "value"]), float(t.loc[n, "se_robust"])] for n in slopes},
            "hessian_neg_def": tv.hessian_neg_def, "finals": tv.meta.get("finals"),
            "duration_at": {lab: tv.expected_duration(zz).tolist() for lab, zz in at},
            "ergodic_at": {lab: tv.ergodic_shares(zz).tolist() for lab, zz in at},
            "share": tv.smoothed.mean().tolist(), "rcm": tv.rcm()}


def _ergodic_share(r, z):
    """Long-run share of High-MEF hours implied by the TVTP transition matrix at a fixed z."""
    stay = 1 - 1 / r.expected_duration(z)
    leave0, leave1 = 1 - stay[0], 1 - stay[1]
    return float(leave0 / (leave0 + leave1))


# ----------------------------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------------------------
def fig_regime_msm(df, r):
    xi = r["smoothed"][1]
    E = df.loc[xi.index, "emissions"] / 1e3
    state = (xi > 0.5).astype(int)
    fig, (ax1, ax2) = pp.figure("text", 0.55, 2, 1, sharex=True)
    for k in [0, 1]:
        m = state == k
        ax1.scatter(E.index[m], E[m], s=0.3, color=REG_COLORS[k], rasterized=True, linewidths=0)
    ax1.set_ylabel("Emissions (kt CO$_2$/h)")
    ax1.set_ylim(top=350)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    ax1.legend(handles=[Line2D([], [], color=REG_COLORS[1], marker="o", ms=4, ls="", label="High-MEF regime"),
                        Line2D([], [], color=REG_COLORS[0], marker="o", ms=4, ls="", label="Low-MEF regime")],
               loc="upper center", ncol=2, frameon=False, fontsize=8, columnspacing=2.0)
    ma = xi.rolling(24 * 30, center=True, min_periods=24).mean()
    ax2.fill_between(xi.index, 0, xi, color=REG_COLORS[1], alpha=0.32, lw=0, rasterized=True)
    ax2.plot(xi.index, ma, color=REG_COLORS[1], lw=1.2)
    ax2.set_ylim(0, 1.02)
    ax2.set_ylabel("Pr(High-MEF)")
    ax2.set_xlabel("Date")
    ax2.set_ylim(0, 1.25)
    ax2.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax2.legend(handles=[Patch(fc=REG_COLORS[1], alpha=0.32, ec="none", label="Hourly"),
                        Line2D([], [], color=REG_COLORS[1], lw=1.2, label="30-day moving average")],
               loc="upper center", ncol=2, frameon=False, fontsize=8, handlelength=2.2, handleheight=0.8, columnspacing=2.0)
    ax2.xaxis.set_major_locator(mdates.YearLocator())
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    pp.panel_labels(np.array([ax1, ax2]), x=-0.08)
    fig.align_ylabels([ax1, ax2])
    return fig


def hourly_expected_mef(df, r, mask):
    """Hour-of-day expected MEF sum_k xibar_k(h) beta_k over the hours in mask, with a 95% band."""
    sm = r["smoothed"]
    xi = sm[mask.reindex(sm.index).to_numpy()]
    hours = df.loc[xi.index, "hour"]
    xbar = xi.groupby(hours.to_numpy()).mean()
    V = r["mef_cov"]
    mef = xbar.to_numpy() @ r["mef"]
    se = np.sqrt(np.einsum("hi,ij,hj->h", xbar.to_numpy(), V, xbar.to_numpy()))
    return pd.DataFrame({"mef": mef, "lo": mef - 1.96 * se, "hi": mef + 1.96 * se,
                         "p_coal": xbar[1].to_numpy()}, index=xbar.index)


def fig_hourly_mef(df, groups, lo, hi, diff):
    """(a) Hour-of-day expected MEF on cheap- and expensive-gas days (lowest / highest third of z), lines labelled directly;
    (b) mean net load by hour in the two groups (grouped bars)."""
    fig, (ax, axd) = pp.figure("text", 0.62, 2, 1, sharex=True, gridspec_kw={"height_ratios": [2.4, 1.2]})
    cols = {"cheap": pp.GAS_GROUP["cheap"], "dear": pp.GAS_GROUP["expensive"]}
    style = {"cheap": ("-", "o"), "dear": ("--", "s")}
    for key, name, h, _ in groups:
        x = h.index + 1
        ax.plot(x, h["mef"], color=cols[key], ls=style[key][0], lw=1.3, marker=style[key][1], ms=3.2, markevery=2)
        pp.ci_band(ax, x, h["lo"], h["hi"], cols[key], alpha=0.18)
    ax.set_ylabel("Expected fossil MEF (t CO$_2$/MWh)")
    sec = ax.secondary_yaxis("right", functions=(lambda m: coal_share(m, lo, hi), lambda s: lo + s * (hi - lo)))
    sec.set_ylabel("Marginal coal share $s$")
    for j, (key, name, h, mask) in enumerate(groups):          # (b) mean net load by hour in each group, as grouped bars
        nl = (df.loc[mask.reindex(df.index).fillna(False).to_numpy(), "net_load"] / 1e3).groupby(
            df.loc[mask.reindex(df.index).fillna(False).to_numpy(), "hour"]).mean()
        axd.bar(nl.index + 1 + (j - 0.5) * 0.4, nl.to_numpy(), width=0.4, color=cols[key], lw=0)
    axd.set_ylim(0, 600)
    ax.set_ylim(top=ax.get_ylim()[1] + 0.008)                 # headroom for the legend
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    ax.legend(handles=[Line2D([], [], color=cols[k], ls=style[k][0], lw=1.3, marker=style[k][1], ms=3.2, label=nm.split(" (")[0])
                       for k, nm, _, _ in groups], loc="upper center", ncol=2, frameon=False, fontsize=8, handlelength=2.2,
              columnspacing=1.6)
    axd.legend(handles=[Patch(fc=cols[k], ec="none", label=nm.split(" (")[0]) for k, nm, _, _ in groups], loc="upper left",
               ncol=2, frameon=False, fontsize=8, handlelength=2.0, handleheight=0.8)
    axd.set_ylabel("Net load" + chr(10) + "(GWh/h)")
    axd.set_xlabel("Hour of day (local, hour ending)")
    axd.set_xticks([1, 6, 12, 18, 24])
    axd.tick_params(axis="x", which="minor", bottom=False)
    pp.panel_labels(np.array([ax, axd]), x=-0.08)
    fig.align_ylabels([ax, axd])
    return fig


def outputs(df, lo, hi, cfg, main):
    """Marginal-fuel and hour-of-day tables and the two figures, from the main model (TVTP MSI-ARX).

    The hour-of-day profile compares
    days with cheap and with expensive gas (lowest and highest third of the lagged ln Henry Hub price z)."""
    tables = ROOT / cfg["paths"]["output"] / "tables"
    # driver is the fuel-sum net load, the paper's single load measure (not the reported-demand-based net_load).
    mf = marginal_fuel(df, main["smoothed"], driver="net_load_fuelsum")
    mf.to_csv(tables / "us48_marginal_fuel.csv")

    z = main["z"].reindex(df.index)
    zd = z.groupby(df["local_date"]).first()
    q1, q2 = zd.quantile([1 / 3, 2 / 3])
    cheap, dear = (z <= q1), (z >= q2)
    h_cheap = hourly_expected_mef(df, main, cheap)
    h_dear = hourly_expected_mef(df, main, dear)
    pd.concat({"cheap": h_cheap, "dear": h_dear}, names=["group", "hour"]).to_csv(tables / "us48_hourly_mef.csv")
    wd = np.column_stack([h_cheap["p_coal"] - h_dear["p_coal"], h_dear["p_coal"] - h_cheap["p_coal"]])
    diff = pd.DataFrame({"diff": h_dear["mef"] - h_cheap["mef"],
                         "se": np.sqrt(np.einsum("hi,ij,hj->h", wd, main["mef_cov"], wd))}, index=h_cheap.index)
    diff.to_csv(tables / "us48_hourly_mef_diff.csv")
    groups = [("cheap", f"Cheap gas (Henry Hub in lowest third, at most {np.exp(q1):.2f} $/MMBtu)", h_cheap, cheap),
              ("dear", f"Expensive gas (highest third, at least {np.exp(q2):.2f} $/MMBtu)", h_dear, dear)]

    for name, fig in [("Regime_MSM", fig_regime_msm(df, main)), ("Hourly_mef", fig_hourly_mef(df, groups, lo, hi, diff))]:
        save_figure(fig, name)
        plt.close(fig)
    xi = main["smoothed"]
    years = df.loc[xi.index, "year"]
    return {"main_model": "msi_tvtp",
            "mef": list(main["mef"]), "duration_at_mean_z": list(main["duration"]), "rcm": main["rcm"],
            "marginal_fuel_coal_share": mf.groupby("regime")["coal_share"].first().tolist(),
            "annual": {int(y): {"expected_mef": float((g.to_numpy() @ main["mef"]).mean()),
                                "high_share": float(g[1].mean())} for y, g in xi.groupby(years.to_numpy())},
            "z_terciles": [float(q1), float(q2)], "gas_terciles_usd": [float(np.exp(q1)), float(np.exp(q2))],
            "hourly_dear_minus_cheap_mean": float(diff["diff"].mean()),
            "hourly_diff_range": [float(diff["diff"].min()), float(diff["diff"].max())],
            "hourly_diff_largest_hour": int(diff["diff"].abs().idxmax()) + 1,
            "hourly_diff_significant_hours": [int(h) + 1 for h in diff.index[diff["diff"].abs() > 1.96 * diff["se"]]]}


def main(figures_only=False):
    cfg = load_config()
    pp.set_style()
    df = load_region(REGION, cfg)
    lo, hi = bounds(df)
    tables = ROOT / cfg["paths"]["output"] / "tables"
    models_dir = ROOT / "output" / "models"
    if figures_only:
        main_m = joblib.load(models_dir / f"{REGION}_msi_tvtp.joblib")
        res = outputs(df, lo, hi, cfg, main_m)
        (tables / "us48_main_summary.json").write_text(json.dumps(res, indent=2, default=float))
        print(json.dumps(res, indent=2, default=float))
        return

    models, des = fit_all(df, lo, hi, cfg)
    save_models(models)
    mt = model_table(models, lo, hi)
    mt.to_csv(tables / "us48_models.csv", index=False)
    for name in ["msi", "msi_tvtp", "msih", "msi_k3", "msi_k3_tvtp"]:
        models[name].table().to_csv(tables / f"us48_{name}_params.csv", index=False)

    msi = models["msi"]
    summary = {
        "bounds": {"theta_gas": lo, "theta_coal": hi},
        "linear_mef": float(models["linear"]["params"]["dG"]),
        "LR_msi_vs_linear": 2 * (msi.llf - models["linear"]["llf"]),
        "LR_k3_vs_k2": 2 * (models["msi_k3"].llf - msi.llf),
        "k3_tvtp": k3_tvtp_summary(models),
        "bic": {n: (r["bic"] if n == "linear" else r.bic) for n, r in models.items()},
        "msi": {"mef": msi.mef.tolist(), "se": msi.mef_se().tolist(), "s_k": coal_share(msi.mef, lo, hi).tolist(),
                "duration": msi.expected_duration().tolist(), "share": msi.smoothed.mean().tolist(), "rcm": msi.rcm()},
        "tvtp": tvtp_summary(models),
        "annual": {int(y): {"expected_mef": float((msi.smoothed.loc[g.index] @ msi.mef).mean()),
                            "coal_margin_share": float(msi.smoothed.loc[g.index, 1].mean())}
                   for y, g in df.loc[msi.smoothed.index].groupby("year")},
    }
    res = outputs(df, lo, hi, cfg, models["msi_tvtp"].to_dict())
    (tables / "us48_main_summary.json").write_text(json.dumps(res, indent=2, default=float))
    (tables / "us48_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    import sys
    main(figures_only="--figures-only" in sys.argv)
