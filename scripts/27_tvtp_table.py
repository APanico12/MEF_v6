"""27_tvtp_table - do gas prices belong in the transition probabilities? (main-text table of Section 5.4)

For each region: likelihood-ratio test of constant transitions (d_1 = d_2 = 0, chi2(2)) between the two-regime MSI-ARX with
constant and with gas-price transitions (same data, same regressors), the price coefficients d_i of
p_ii,t = Lambda(c_i + d_i z_{t-1}) with robust standard errors, the regime MEFs under both specifications (the price
terms should leave them unchanged), and the long-run share of High-MEF hours, pi_2(z) = (1-p11)/(2-p11-p22), at the mean
gas price of the cheapest and of the most expensive third of the sample hours.
Outputs: output/tables/tvtp_test.json, paper/tables/tvtp_test.tex.
"""
import json

import joblib
import numpy as np
from scipy import stats

from mef.data import ROOT

MODELS = ROOT / "output" / "models"
REGIONS = ["MISO", "PJM", "ERCO", "US48", "CISO"]
NAME = {"US48": "Contiguous U.S.", "PJM": "PJM", "MISO": "MISO", "ERCO": "ERCOT", "CISO": "CAISO (benchmark)$^a$"}


def lam(x):
    return 1.0 / (1.0 + np.exp(-x))


def row(region):
    a = joblib.load(MODELS / f"{region}_msi.joblib")
    b = joblib.load(MODELS / f"{region}_msi_tvtp.joblib")
    n, v, se = list(b["names"]), np.asarray(b["vector"]), np.asarray(b["se_robust"])
    g = lambda k: float(v[n.index(k)])
    s = lambda k: float(se[n.index(k)])
    c, d = [g("tv_c[0]"), g("tv_c[1]")], [g("tv_d[0]"), g("tv_d[1]")]
    z = np.asarray(b["z"], float)
    z = z[np.isfinite(z)]
    lo, hi = np.sort(z)[: len(z) // 3].mean(), np.sort(z)[-(len(z) // 3):].mean()

    def pi2(zz):
        p11, p22 = lam(c[0] + d[0] * zz), lam(c[1] + d[1] * zz)
        return (1 - p11) / (2 - p11 - p22)

    def dur(zz):
        return [float(1.0 / (1.0 - lam(c[i] + d[i] * zz))) for i in range(2)]

    lr = 2 * (b["llf"] - a["llf"])
    mef_c, mef_t = np.asarray(a["mef"]), np.asarray(b["mef"])
    return {"lr": float(lr), "p": float(stats.chi2.sf(lr, 2)), "d": d, "d_se": [s("tv_d[0]"), s("tv_d[1]")],
            "mef_const": mef_c.tolist(), "mef_tvtp": mef_t.tolist(), "mef_change": float(np.abs(mef_c - mef_t).max()),
            "dur_cheap": dur(lo), "dur_dear": dur(hi),
            "pi_cheap": float(pi2(lo)), "pi_dear": float(pi2(hi)), "z_cheap": float(lo), "z_dear": float(hi),
            "hessian_neg_def": bool(b["hessian_neg_def"])}


def latex(res):
    rows = [r"\begin{tabular}{lrrrrrrr}", r"\toprule",
            r" & \multicolumn{2}{c}{LR test} & \multicolumn{2}{c}{Price coefficient $d_i$ (s.e.)} & \multicolumn{3}{c}{Cheap gas / expensive gas} \\",
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-8}",
            r"Region & $\chi^2_2$ & $p$ & Low-MEF & High-MEF & $D_{\mathrm{Low}}$ (h) & $D_{\mathrm{High}}$ (h) & High-MEF share (\%) \\", r"\midrule"]
    for r in REGIONS:
        o = res[r]
        p = "$<$0.001" if o["p"] < 0.001 else f"{o['p']:.3f}"
        rows.append(f"{NAME[r]} & {o['lr']:.1f} & {p} & {o['d'][0]:.2f} ({o['d_se'][0]:.2f}) & "
                    f"{o['d'][1]:.2f} ({o['d_se'][1]:.2f}) & "
                    f"{o['dur_cheap'][0]:.1f} / {o['dur_dear'][0]:.1f} & {o['dur_cheap'][1]:.1f} / {o['dur_dear'][1]:.1f} & "
                    f"{100 * o['pi_cheap']:.0f} / {100 * o['pi_dear']:.0f} \\\\"
                    .replace("-", "$-$"))
    return "\n".join(rows + [r"\bottomrule", r"\end{tabular}"]) + "\n"


def main():
    res = {r: row(r) for r in REGIONS}
    (ROOT / "output" / "tables" / "tvtp_test.json").write_text(json.dumps(res, indent=1))
    (ROOT / "paper" / "tables" / "tvtp_test.tex").write_text(latex(res))
    for r, o in res.items():
        print(r, f"LR {o['lr']:.1f} p {o['p']:.3g}", "d", np.round(o["d"], 3), "se", np.round(o["d_se"], 3),
              "MEF", np.round(o["mef_const"], 3), np.round(o["mef_tvtp"], 3),
              f"pi2 cheap {100 * o['pi_cheap']:.0f}% expensive {100 * o['pi_dear']:.0f}%  z {o['z_cheap']:.2f}/{o['z_dear']:.2f}",
              "Hess ok" if o["hessian_neg_def"] else "Hessian NOT neg def")


if __name__ == "__main__":
    main()
