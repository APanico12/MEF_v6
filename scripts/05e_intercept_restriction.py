"""05e_intercept_restriction - does the regime-specific intercept matter?

For each region and model, the restriction mu_1 = mu_2 (constant moved to the common block) is
estimated with 10 random starts plus a start at the unrestricted optimum with the two intercepts
averaged (load-if-exists: output/models/<region>_<model>_mucommon.joblib). With k = 2 under both
hypotheses the slope identifies the regimes, so the tests are standard chi2(1):
  LR    2 (llf_unrestricted - llf_restricted)
  Wald  (mu_2 - mu_1)^2 / Var, Var from the unrestricted robust covariance H^-1 S H^-1
        (S: 48-lag Newey-West variance of the smoothed scores), as in MSARXResults.
Also reported: Delta BIC (restricted - unrestricted), the regime MEFs under both specifications
and the agreement of the High-MEF classification (P > 0.5).
Rows: the main model (TVTP) in US48, PJM, MISO and ERCO; the constant-transition model in US48 and
CISO (CISO is reported with constant transitions in the paper); CISO TVTP for completeness.
Outputs: output/tables/rob_intercept.csv|tex, intercept_restriction.json.
"""
import dataclasses
import json
import warnings

import joblib
import numpy as np
import pandas as pd
from scipy import stats

from mef.data import ROOT, tvtp_driver, load_config, load_region
from mef.identity import bounds
from mef.msarx import MSARX, Params, build_design, hac

warnings.simplefilter("ignore")
MODELS = ROOT / "output" / "models"
ROWS = [("PJM", "msi_tvtp"), ("MISO", "msi_tvtp"), ("ERCO", "msi_tvtp"), ("US48", "msi_tvtp"),
        ("US48", "msi"), ("CISO", "msi"), ("CISO", "msi_tvtp")]
NAMES = {"ERCO": "ERCOT", "CISO": "CAISO", "US48": "Contiguous U.S."}
LABEL = {"msi_tvtp": "TVTP", "msi": "constant"}


def common_intercept(des):
    ic = des.names_s.index("const")
    keep = [j for j in range(des.Xs.shape[1]) if j != ic]
    return dataclasses.replace(des, Xs=des.Xs[:, keep], names_s=[des.names_s[j] for j in keep],
                               Xc=np.column_stack([des.Xs[:, ic], des.Xc]), names_c=["const"] + des.names_c), ic, keep


def wald_mu(mod, p, names, vector):
    """Robust Wald statistic for mu_2 = mu_1 in the unrestricted model."""
    H = mod.hessian(p)
    Hinv = np.linalg.inv(H)
    V = Hinv @ hac(mod.scores(p, mod.e_step(p)), 48) @ Hinv
    i0, i1 = names.index("const[0]"), names.index("const[1]")
    diff = vector[i1] - vector[i0]
    var = V[i0, i0] + V[i1, i1] - 2 * V[i0, i1]
    return float(diff), float(np.sqrt(var)), float(diff ** 2 / var)


def main():
    cfg = load_config()
    tables = ROOT / cfg["paths"]["output"] / "tables"
    rows, out = [], {}
    for region, name in ROWS:
        tvtp = name == "msi_tvtp"
        df = load_region(region, cfg)
        lo, hi = bounds(df)
        des = build_design(df, form="ecm", z=tvtp_driver(df, cfg) if tvtp else None)
        m_u = joblib.load(MODELS / f"{region}_{name}.joblib")
        mod_u = MSARX(des, tvtp=tvtp)
        p_u = mod_u.unpack(np.asarray(m_u["vector"]))
        dr, ic, keep = common_intercept(des)
        path = MODELS / f"{region}_{name}_mucommon.joblib"
        if not path.exists():
            start = Params(p_u.b[:, keep].copy(), np.r_[p_u.b[:, ic].mean(), p_u.c], p_u.sigma2.copy(),
                           P=None if tvtp else p_u.P.copy(), tv=p_u.tv.copy() if tvtp else None)
            r = MSARX(dr, tvtp=tvtp).fit(bounds=(lo, hi), n_starts=10, short_iter=30, n_best=4, em_iter=400,
                                         seed=51, n_jobs=-1, verbose=False, extra_starts=[start])
            joblib.dump(r.to_dict(), path)
        m_r = joblib.load(path)
        diff, se, wald = wald_mu(mod_u, p_u, m_u["names"], np.asarray(m_u["vector"]))
        lr = max(2 * (m_u["llf"] - m_r["llf"]), 0.0)
        xu, xr = m_u["smoothed"][1], m_r["smoothed"][1].reindex(m_u["smoothed"].index)
        res = {"region": region, "model": name, "llf_u": m_u["llf"], "llf_r": m_r["llf"], "LR": lr,
               "p_LR": float(stats.chi2.sf(lr, 1)), "mu_diff": diff, "mu_diff_se": se, "Wald": wald,
               "p_Wald": float(stats.chi2.sf(wald, 1)), "dBIC": float(m_r["bic"] - m_u["bic"]),
               "mef_u": list(map(float, m_u["mef"])), "mef_r": list(map(float, m_r["mef"])),
               "max_abs_dmef": float(np.max(np.abs(np.asarray(m_r["mef"]) - np.asarray(m_u["mef"])))),
               "in_bounds_r": bool(np.all((np.asarray(m_r["mef"]) >= lo) & (np.asarray(m_r["mef"]) <= hi))),
               "agreement": float(((xu > 0.5) == (xr > 0.5)).mean()), "theta": [lo, hi]}
        out[f"{region}|{name}"] = res
        print({k: (np.round(v, 4).tolist() if isinstance(v, (list, float)) else v) for k, v in res.items()}, flush=True)
        pf = lambda x: "$<$0.001" if x < 0.001 else f"{x:.3f}"
        rows.append([NAMES.get(region, region), LABEL[name],
                     f"{diff * 1e3:+.0f} ({se * 1e3:.0f})", f"{lr:.1f}", pf(res["p_LR"]), f"{wald:.1f}",
                     pf(res["p_Wald"]), f"{res['dBIC']:+.1f}",
                     " / ".join(f"{x:.4f}" for x in res["mef_u"]), " / ".join(f"{x:.4f}" for x in res["mef_r"]),
                     f"{100 * res['agreement']:.1f}"])
    pd.DataFrame(out.values()).to_csv(tables / "rob_intercept.csv", index=False)
    (tables / "intercept_restriction.json").write_text(json.dumps(out, indent=1, default=float))
    lines = [r"\begin{tabular}{llrrrrrrllr}", r"\toprule",
             r"Region & Transitions & $\mu_2-\mu_1$ (t/h, s.e.) & LR & $p$ & Wald & $p$ & $\Delta$BIC & "
             r"MEFs, switching $\mu$ & MEFs, common $\mu$ & Agreement (\%) \\", r"\midrule"]
    lines += [" & ".join(r) + r" \\" for r in rows]
    lines += [r"\bottomrule", r"\end{tabular}"]
    (tables / "rob_intercept.tex").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
