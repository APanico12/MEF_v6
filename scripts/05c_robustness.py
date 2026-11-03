"""05c_robustness - robustness results of the regime model.

Fits (load-if-exists in output/models; otherwise estimated here):
  US48_ecm_swG1      ECM + regime-specific coefficient on G_{t-1}            (nested test, chi2(1))
  US48_ecm_swG1E1    ECM + regime-specific G_{t-1} and E_{t-1}                (nested test, chi2(2))
  US48_msih_k3       three-state MSIH (switching intercept, slope, variance)
  <ISO>_msih_k2/k3   MSIH for PJM, MISO, ERCO
Tables (output/tables, Online Supplement):
  rob_k23            US48 two- vs three-state estimates
  rob_ciso_years     CISO: probability of the higher-MEF state and EIA's gas factor by year
  rob_ciso_sk        CISO: s_k with full-sample, period and "other"-corrected factors
output/tables/us48_msih_k3_params.csv: coefficients of the three-state MSIH (SI coefficient table).
output/tables/robustness.json: k23 (RCM, RMM, metered s_k); k_invariance (expected MEF under k = 2 and k = 3);
  ecm_nested (nested tests of the level relation); character (correlation of the MSIH high-variance probability with the High-MEF probability of the main and of the constant-transition MSI-ARX, and its mean by year);
  msih3 (three-state MSIH, US48 and ISOs); application (flat / battery / EV, state vs. static, under MSI, k = 3, MSIH,
  MSIH k = 3); ciso (regimes by year, EIA gas factor, 2021 break LR, corrected s_k); aggregation (ISO high-regime
  probabilities conditional on the US48 state); msdr (Ben Amor et al. specification, with and without seasonal terms).
Requires 05, 07 (MSI fits) and the data from 01.
"""
import dataclasses
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from mef.application import carbon_value, demand_side_mefs, mef_series, price_periods, profiles
from mef.data import ROOT, tvtp_driver, load_config, load_region
from mef.identity import bounds, marginal_fuel
from mef.msarx import MSARX, Params, build_design

warnings.simplefilter("ignore")
MODELS = ROOT / "output" / "models"
ISOS = ["PJM", "MISO", "ERCO"]


def wmean(x, w):
    return float((np.asarray(x) * np.asarray(w)).sum() / np.asarray(w).sum())


def load_or_fit(name, fit):
    path = MODELS / f"{name}.joblib"
    if not path.exists():
        print(f"fitting {name} ...", flush=True)
        joblib.dump(fit().to_dict(), path)
    return joblib.load(path)


def move_to_switching(d, cols):
    ic = [d.names_c.index(c) for c in cols]
    keep = [i for i in range(len(d.names_c)) if i not in ic]
    return dataclasses.replace(d, Xs=np.column_stack([d.Xs, d.Xc[:, ic]]), Xc=d.Xc[:, keep],
                               names_s=d.names_s + list(cols), names_c=[d.names_c[i] for i in keep]), ic, keep


def latex(t, header, spec):
    lines = [r"\begin{tabular}{" + spec + "}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    lines += [" & ".join(str(v) for v in row) + r" \\" for row in t]
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}"]) + "\n"


def fmt(v, f):
    return " / ".join(format(x, f) for x in v)


def application(df, m, periods):
    ds = demand_side_mefs(df, m)
    cv = carbon_value(df, mef_series(df, m, ds["beta"], ds["static"]), profiles(df), periods)
    return cv.set_index(["profile", "period"])


def main():
    cfg = load_config()
    tables = ROOT / cfg["paths"]["output"] / "tables"
    out = {}

    # ------------------------------------------------------------------ US48 fits
    df = load_region("US48", cfg)
    lo, hi = bounds(df)
    des = build_design(df, form="ecm")
    msi, k3, msih = (joblib.load(MODELS / f"US48_{n}.joblib") for n in ("msi", "msi_k3", "msih"))
    main_m = joblib.load(MODELS / "US48_msi_tvtp.joblib")          # main model: TVTP MSI-ARX, k = 2
    p0 = MSARX(des, k=2).unpack(np.asarray(msi["vector"]))
    nested = {}
    for name, cols, seed in (("ecm_swG1", ["G_l1"], 11), ("ecm_swG1E1", ["G_l1", "y_l1"], 12)):
        dg, ic, keep = move_to_switching(des, cols)
        start = Params(np.column_stack([p0.b, np.tile(p0.c[ic], (2, 1))]), p0.c[keep].copy(), p0.sigma2.copy(), P=p0.P.copy())
        nested[name] = load_or_fit(f"US48_{name}", lambda dg=dg, start=start, seed=seed: MSARX(dg, k=2).fit(
            bounds=(lo, hi), n_starts=16, short_iter=30, n_best=3, em_iter=400, seed=seed, n_jobs=3, extra_starts=[start]))
    msih3 = load_or_fit("US48_msih_k3", lambda: MSARX(des, k=3, switching_variance=True).fit(
        bounds=(lo, hi), n_starts=24, short_iter=30, n_best=3, em_iter=400, seed=13, n_jobs=3))
    v, se, sc = (np.asarray(msih3[k]) for k in ("vector", "se_robust", "se_conv"))   # for the SI coefficient table
    pd.DataFrame({"param": msih3["names"], "value": v, "se_robust": se, "se_conv": sc, "t_robust": v / se}).to_csv(
        tables / "us48_msih_k3_params.csv", index=False)

    idx = msi["smoothed"].index
    year = df.loc[idx, "year"].to_numpy()
    ph = main_m["smoothed"][1].loc[idx]
    sk = lambda b: (np.asarray(b) - lo) / (hi - lo)
    s_tilde = lambda m: marginal_fuel(df, m["smoothed"]).groupby("regime")["coal_share"].first().to_numpy()

    # ------------------------------------------------------------------ rob_k23 (SI)
    rows = []
    rcm = lambda m: 100 * len(m["mef"]) ** len(m["mef"]) * np.mean(np.prod(m["smoothed"].to_numpy(), axis=1))
    rmm = lambda m: 100 * (1 - m["smoothed"].to_numpy().max(axis=1).mean()) / (1 - 1 / len(m["mef"]))
    for lab, m in (("$k=2$, TVTP (main)", main_m), ("$k=2$, constant", msi), ("$k=3$, constant", k3)):
        rows.append([lab, fmt(m["mef"], ".3f"), fmt(sk(m["mef"]), ".2f"), fmt(s_tilde(m), ".2f"),
                     fmt(100 * m["smoothed"].mean(), ".0f"), fmt(m["duration"], ".1f"),
                     f"{rcm(m):.0f}", f"{rmm(m):.0f}"])      # recomputed: the saved k3 dict predates the k^k fix
    # models as columns: eight measure columns would run past the right margin
    measures = ["MEF (t/MWh)", "$s_k$", r"$\tilde s_k$", r"Hours (\%)", "Duration (h)", "RCM", "RMM"]
    by_measure = [[name] + [r[i + 1] for r in rows] for i, name in enumerate(measures)]
    (tables / "rob_k23.tex").write_text(latex(by_measure, [""] + [r[0] for r in rows], "llll"))
    out["k23"] = {"rcm_k3": rcm(k3), "rmm": {"main": rmm(main_m), "k2": rmm(msi), "k3": rmm(k3)},
                  "s_tilde_main": s_tilde(main_m).tolist(), "s_tilde_k2": s_tilde(msi).tolist(),
                  "s_tilde_k3": s_tilde(k3).tolist()}

    # ------------------------------------------------------------------ k-invariance and application robustness
    periods = price_periods(df, tvtp_driver(df, cfg))        # whole sample, cheap gas, expensive gas
    e2 = main_m["smoothed"].loc[idx].to_numpy() @ np.asarray(main_m["mef"])
    ec = msi["smoothed"].loc[idx].to_numpy() @ np.asarray(msi["mef"])
    e3 = k3["smoothed"].loc[idx].to_numpy() @ np.asarray(k3["mef"])
    ann = pd.DataFrame({"main": e2, "const": ec, "k3": e3}, index=idx).groupby(year).mean()
    us_models = {"TVTP (main)": main_m, "MSI": msi, "MSI $k=3$": k3, "MSIH": msih, "MSIH $k=3$": msih3}
    app = {("US48", n): application(df, m, periods) for n, m in us_models.items()}
    out["k_invariance"] = {"corr_k3": float(np.corrcoef(e2, e3)[0, 1]), "mad_k3": float(np.abs(e2 - e3).mean()),
                           "corr_const": float(np.corrcoef(e2, ec)[0, 1]), "mad_const": float(np.abs(e2 - ec).mean()),
                           "annual": ann.round(4).to_dict()}

    # ------------------------------------------------------------------ nested ECM tests
    out["ecm_nested"] = {}
    for name, df_ in (("ecm_swG1", 1), ("ecm_swG1E1", 2)):
        g = nested[name]
        v = dict(zip(g["names"], g["vector"]))
        lr = 2 * (g["llf"] - msi["llf"])
        lam = [v[f"G_l1[{s}]"] for s in (0, 1)]
        y1 = [v.get(f"y_l1[{s}]", v.get("y_l1")) for s in (0, 1)]
        alpha = [1 - (y1[s] + v["y_l2"] + v["y_l24"]) for s in (0, 1)]
        kappa = [(lam[s] + v["G_l2"] + v["G_l24"]) / alpha[s] for s in (0, 1)]
        out["ecm_nested"][name] = {"llf": g["llf"], "LR": lr, "df": df_, "p": float(stats.chi2.sf(lr, df_)),
                                   "mef": list(g["mef"]), "lambda1": lam, "alpha": alpha, "kappa": kappa}

    # ------------------------------------------------------------------ regime character (MSI vs MSIH)
    hv = int(np.argmax(msih["sigma2"]))
    phv = msih["smoothed"][hv].loc[idx]
    out["character"] = {"corr_msi_high_msih_hv": float(np.corrcoef(ph, phv)[0, 1]),
                        "corr_msi_const_high_msih_hv": float(np.corrcoef(msi["smoothed"][int(np.argmax(msi["mef"]))].loc[idx],
                                                                          phv)[0, 1]),
                        "msih_hv_share_by_year": {int(y): float(s) for y, s in phv.groupby(year).mean().items()}}

    # ------------------------------------------------------------------ three-state MSIH, US48 and ISOs
    out["msih3"] = {}
    iso = {}
    for region in ["US48"] + ISOS:
        if region == "US48":
            d_r, lo_r, hi_r, m_msi, m3 = df, lo, hi, main_m, msih3
        else:
            d_r = load_region(region, cfg)
            lo_r, hi_r = bounds(d_r)
            des_r = build_design(d_r, form="ecm")
            m_msi = joblib.load(MODELS / f"{region}_msi_tvtp.joblib")          # main model
            m_c = joblib.load(MODELS / f"{region}_msi.joblib")                 # constant transitions
            m2 = load_or_fit(f"{region}_msih_k2", lambda des_r=des_r, lo_r=lo_r, hi_r=hi_r: MSARX(
                des_r, k=2, switching_variance=True).fit(bounds=(lo_r, hi_r), n_starts=24, short_iter=30, n_best=3,
                                                          em_iter=400, seed=22, n_jobs=3))
            m3 = load_or_fit(f"{region}_msih_k3", lambda des_r=des_r, lo_r=lo_r, hi_r=hi_r: MSARX(
                des_r, k=3, switching_variance=True).fit(bounds=(lo_r, hi_r), n_starts=24, short_iter=30, n_best=3,
                                                          em_iter=400, seed=23, n_jobs=3))
            iso[region] = (d_r, m_msi, m2, m3, m_c)
        sig = np.sqrt(np.asarray(m3["sigma2"]))
        order = np.argsort(m3["mef"])
        xi3 = m3["smoothed"]
        hi_msi = m_msi["smoothed"][int(np.argmax(m_msi["mef"]))].reindex(xi3.index)
        hv3 = int(np.argmax(sig))
        rest = sorted([k for k in range(3) if k != hv3], key=lambda k: m3["mef"][k])
        cond = xi3[rest[1]] / (xi3[rest[0]] + xi3[rest[1]])
        cov = np.asarray(m3["mef_cov"])
        gap = m3["mef"][rest[1]] - m3["mef"][rest[0]]
        gse = np.sqrt(cov[rest[1], rest[1]] + cov[rest[0], rest[0]] - 2 * cov[rest[1], rest[0]])
        agree = float(((hi_msi > 0.5) == (cond > 0.5)).mean())
        st = marginal_fuel(d_r, xi3).groupby("regime")["coal_share"].first().to_numpy()
        out["msih3"][region] = {"mef": np.asarray(m3["mef"])[order].tolist(), "sigma": sig[order].tolist(),
                                "share": xi3.mean().to_numpy()[order].tolist(),
                                "duration": np.asarray(m3["duration"])[order].tolist(),
                                "s_k": ((np.asarray(m3["mef"]) - lo_r) / (hi_r - lo_r))[order].tolist(),
                                "s_tilde": st[order].tolist(), "gap": float(gap), "gap_se": float(gse),
                                "agree": agree, "corr_cond": float(np.corrcoef(hi_msi, cond)[0, 1]),
                                "llf": m3["llf"], "bic": float(m3["bic"])}

    # ------------------------------------------------------------------ application robustness (US48 + ISOs)
    for region, (d_r, m_msi, m2, m3, m_c) in iso.items():
        per_r = price_periods(d_r, tvtp_driver(d_r, cfg))
        for n, m in (("TVTP (main)", m_msi), ("MSI", m_c), ("MSIH", m2), ("MSIH $k=3$", m3)):
            app[(region, n)] = application(d_r, m, per_r)
    out["application"] = {}
    for region in ISOS + ["US48"]:
        for n in ("TVTP (main)", "MSI", "MSI $k=3$", "MSIH", "MSIH $k=3$"):
            if (region, n) not in app:
                continue
            a = app[(region, n)]
            out["application"][f"{region}|{n}"] = {f"{p}|{q}": float(a.loc[(p, q), "state_vs_static_pct"])
                                                   for p in ("flat", "battery", "ev") for q in periods}

    # ------------------------------------------------------------------ CISO
    dc = load_region("CISO", cfg)
    ci = joblib.load(MODELS / "CISO_msi.joblib")
    dci = build_design(dc, form="ecm")
    X = np.column_stack([dci.Xs, dci.Xc])
    post = (pd.Series(dci.index).dt.year >= 2021).to_numpy().astype(float)
    dgc = dci.Xs[:, dci.names_s.index("dG")]
    r0, rb = sm.OLS(dci.y, X).fit(), sm.OLS(dci.y, np.column_stack([X, post, post * dgc])).fit()
    cidx = ci["smoothed"].index
    lin_llf = r0.llf
    hiR = int(np.argmax(ci["mef"]))
    byyear = pd.DataFrame({"p_high": ci["smoothed"][hiR].groupby(dc.loc[cidx, "year"].to_numpy()).mean(),
                           "theta_gas": dc.loc[cidx, "theta_gas"].groupby(dc.loc[cidx, "year"].to_numpy()).mean()})
    dd = pd.DataFrame({"dO": dc["em_other"].diff(), "dG": dc["gen_cg"].diff(), "tg": dc["theta_gas"],
                       "tc": dc["theta_coal"]}).loc[cidx].dropna()
    corr = []
    for k in range(2):
        w = ci["smoothed"].loc[dd.index, k]
        off = sm.WLS(dd["dO"], sm.add_constant(dd["dG"]), weights=w).fit().params["dG"]
        tg, tc = np.average(dd["tg"], weights=w), np.average(dd["tc"], weights=w)
        b, se = ci["mef"][k], np.sqrt(ci["mef_cov"][k, k])
        corr.append({"mef": float(b), "theta_gas": float(tg), "other_offset": float(off),
                     "s_full": float((b - bounds(dc)[0]) / (bounds(dc)[1] - bounds(dc)[0])),
                     "s_period": float((b - tg) / (tc - tg)), "s_corrected": float((b - off - tg) / (tc - tg)),
                     "se": float(se / (tc - tg))})
    out["ciso"] = {"by_year": byyear.round(4).to_dict(), "LR_break": 2 * (rb.llf - lin_llf),
                   "LR_msi": 2 * (ci["llf"] - lin_llf), "corrected": corr}
    rows = [[str(y), f"{r.p_high:.2f}", f"{r.theta_gas:.4f}"] for y, r in byyear.iterrows()]
    (tables / "rob_ciso_years.tex").write_text(latex(rows, ["Year", "Pr(state with MEF " + f"{ci['mef'][hiR]:.3f})",
                                                            r"EIA $\theta_{gas}$ (t/MWh)"], "lrr"))
    rows = [[f"{c['mef']:.4f}", f"{c['theta_gas']:.4f}", f"{c['other_offset']:+.4f}", f"{c['s_full']:+.4f}",
             f"{c['s_period']:+.4f}", f"{c['s_corrected']:+.4f} ({c['se']:.4f})"] for c in corr]
    (tables / "rob_ciso_sk.tex").write_text(latex(rows, ["MEF", r"Period $\theta_{gas}$", "``Other'' offset",
                                                         r"$s_k$, full-sample $\theta$", r"$s_k$, period $\theta$",
                                                         "$s_k$, corrected (s.e.)"], "rrrrrr"))

    # ------------------------------------------------------------------ aggregation
    out["aggregation"] = {}
    for region, (d_r, m_msi, *_rest) in iso.items():          # main models
        pr = m_msi["smoothed"][int(np.argmax(m_msi["mef"]))].reindex(idx)
        ok = pr.notna()
        out["aggregation"][region] = {"corr": float(np.corrcoef(ph[ok], pr[ok])[0, 1]), "p_hi": wmean(pr[ok], ph[ok]),
                                      "p_lo": wmean(pr[ok], 1 - ph[ok])}

    # ------------------------------------------------------------------ MSDR (Ben Amor et al. 2025) with our seasonal terms
    from mef.benchmarks import _scaled
    from mef.msarx import Design, seasonal_dummies
    ds = _scaled(df).diff().loc[idx]
    D = seasonal_dummies(df).loc[idx]
    out["msdr"] = {}
    # Ben Amor et al.'s specification (dE on a switching intercept and dG, no controls), full sample, two regimes
    for key, Xc, names in (("msdr", np.empty((len(idx), 0)), []), ("msdr_seasonal", D.to_numpy(), list(D.columns))):
        dd = Design(y=ds["E"].to_numpy(), Xs=np.column_stack([np.ones(len(idx)), ds["G"].to_numpy()]), Xc=Xc,
                    names_s=["const", "dG"], names_c=names, index=idx, slope="dG", info={"form": "diff"})
        m = load_or_fit(f"US48_{key}", lambda dd=dd: MSARX(dd, k=2).fit(bounds=(lo, hi), n_starts=24, short_iter=30,
                                                                       n_best=3, em_iter=400, seed=31, n_jobs=3))
        out["msdr"][key] = {"llf": m["llf"], "n_params": m["n_params"], "bic": float(m["bic"]), "mef": list(m["mef"]),
                            "duration": list(m["duration"])}

    (tables / "robustness.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
