"""05g_regional_table - one table with the main model of every region (Section 5.2 of v3).

For PJM, MISO, ERCO, the contiguous U.S. (TVTP main model) and CISO (constant transitions, as reported):
regime MEFs with robust standard errors, the slope gap with its standard error (from the robust covariance of the
two MEFs), the marginal coal shares s_k implied by the MEF (Eq. mef_identity) and s~_k measured from metered
generation alone (the net-load IV route of script 11, read from output/tables/routes.json), the share of hours in the
High-MEF regime, expected durations (TVTP: at the mean fuel-price ratio), RCM and RMM. Everything is read from the
saved fits and routes.json; nothing is re-estimated. Run after script 11.
Outputs: output/tables/regional_main.csv|tex.
"""
import json

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit

from mef.data import ROOT, load_config, load_region
from mef.identity import bounds

ORDER = [("MISO", "msi_tvtp"), ("PJM", "msi_tvtp"), ("ERCO", "msi_tvtp"), ("US48", "msi_tvtp"), ("CISO", "msi")]
LABEL = {"ERCO": "ERCOT", "US48": "Contiguous U.S.", "CISO": "CAISO (benchmark)$^a$"}


def durations(m):
    if m["tvtp"]:
        zbar = np.r_[1.0, np.nanmean(np.asarray(m["z"], dtype=float))]
        return 1 / (1 - expit(np.asarray(m["tv"]) @ zbar))
    return np.asarray(m["duration"])


def f2(v):
    """Two decimals without a negative zero."""
    out = f"{v:.2f}"
    return "0.00" if out == "-0.00" else out


def main():
    cfg = load_config()
    routes = json.loads((ROOT / cfg["paths"]["output"] / "tables" / "routes.json").read_text())
    rows = []
    for region, suffix in ORDER:
        df = load_region(region, cfg)
        lo, hi = bounds(df)
        m = joblib.load(ROOT / "output" / "models" / f"{region}_{suffix}.joblib")
        mef = np.asarray(m["mef"])
        V = np.asarray(m["mef_cov"])
        se = np.sqrt(np.diag(V))
        x = m["smoothed"].to_numpy()
        # v5: s~_k is the net-load IV route of script 11 (fuel-sum load, hour-by-month fixed effects), the value that
        # the routes figure plots, so the table and the figure show one number. It used to be marginal_fuel() with its
        # default driver, net load built from reported demand and no fixed effects, which differed from the figure.
        r = routes["supply"][region]["fe"]["point"]
        st = np.array([r["low"]["s_ivNL"], r["high"]["s_ivNL"]])
        dur = durations(m)
        rows.append({"region": region, "model": suffix, "theta_gas": lo, "theta_coal": hi,
                     "mef_low": mef[0], "se_low": se[0], "mef_high": mef[1], "se_high": se[1],
                     "gap": mef[1] - mef[0], "gap_se": float(np.sqrt(V[0, 0] + V[1, 1] - 2 * V[0, 1])),
                     "s_low": (mef[0] - lo) / (hi - lo), "s_high": (mef[1] - lo) / (hi - lo),
                     "st_low": st[0], "st_high": st[1], "share_high": float(x[:, 1].mean()),
                     "dur_low": dur[0], "dur_high": dur[1],
                     "rcm": 400 * float(np.mean(x[:, 0] * x[:, 1])), "rmm": 200 * (1 - float(x.max(axis=1).mean()))})
    t = pd.DataFrame(rows)
    out = ROOT / cfg["paths"]["output"] / "tables"
    t.to_csv(out / "regional_main.csv", index=False)
    lines = [r"\begin{tabular}{lccccccc}", r"\toprule",
             r" & \multicolumn{2}{c}{MEF (t/MWh)} & Gap & $s_k$ & High-MEF & Duration & RCM / RMM \\",
             r"\cmidrule(lr){2-3}",
             r"Region & Low & High & (t/MWh) & low / high & hours & low / high (h) & \\", r"\midrule"]
    for _, r in t.iterrows():
        lines.append(f"{LABEL.get(r['region'], r['region'])} & {r['mef_low']:.3f} ({r['se_low']:.3f}) & "
                     f"{r['mef_high']:.3f} ({r['se_high']:.3f}) & {r['gap']:.3f} ({r['gap_se']:.3f}) & "
                     f"{f2(r['s_low'])} / {f2(r['s_high'])} & "
                     f"{100 * r['share_high']:.0f}\\% & {r['dur_low']:.1f} / {r['dur_high']:.1f} & "
                     f"{r['rcm']:.0f} / {r['rmm']:.0f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out / "regional_main.tex").write_text("\n".join(lines) + "\n")
    print(t.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
