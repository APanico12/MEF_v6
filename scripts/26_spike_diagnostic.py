"""26_spike_diagnostic - are the extra states of the larger regime models spikes?

Section 5.1 argues that the states which a three-regime model or a switching variance adds are bursts of large residuals
(spikes), not changes in the marginal fuel. This script measures it, without refitting anything.

Spikes: the residuals e_t of the one-regime ARX (same design as the MSI-ARX, OLS) are scaled by a robust standard
deviation, z_t = e_t / (1.4826 MAD(e)); an hour is a spike if |z_t| > Z_SPIKE. For each model state (hard assignment, most
probable regime) the table reports the share of hours, the mean spell, the share of the state's hours that are spikes (the
base rate is the spike share of all hours), the lift over the base rate, and the share of all spikes that fall in the
state. Candidate states: the high-variance state of the two-regime MSIH-ARX, the highest-variance state of the three-regime
MSIH-ARX, the shortest-lived state of the three-regime MSI-ARX (contiguous U.S. only), and, for comparison, the two
regimes of the main model, whose spike shares should not differ much if they are not spike states.

Outputs: output/tables/spike_diagnostic.json, paper/tables/spike_diag.tex (SI).
"""
import json

import joblib
import numpy as np
import pandas as pd

from mef.data import ROOT, load_region
from mef.msarx import build_design

MODELS = ROOT / "output" / "models"
REGIONS = ["MISO", "PJM", "ERCO", "US48", "CISO"]
NAME = {"US48": "Contiguous U.S.", "PJM": "PJM", "MISO": "MISO", "ERCO": "ERCOT", "CISO": "CAISO (benchmark)"}
Z_SPIKE = 4.0
WINDOW = 3          # hours either side of a spike for the clustering statistic


def spells(h):
    h = np.asarray(h, bool)
    starts = np.flatnonzero(h & ~np.r_[False, h[:-1]])
    ends = np.flatnonzero(h & ~np.r_[h[1:], False])
    return float((ends - starts + 1).mean()) if len(starts) else float("nan")


def ols_resid(des):
    X = np.column_stack([des.Xs, des.Xc])
    beta, *_ = np.linalg.lstsq(X, des.y, rcond=None)
    return des.y - X @ beta


def candidate_states(region):
    """(label, probability series of the state) for each model state we examine."""
    out = []

    def load(name):
        f = MODELS / f"{region}_{name}.joblib"
        return joblib.load(f) if f.exists() else None

    f = load("msih_k2") or (load("msih") if region == "US48" else None)
    if f is not None:
        out.append(("MSIH $K=2$: high-variance state", f["smoothed"][int(np.argmax(f["sigma2"]))]))
    f = load("msih_k3")
    if f is not None:
        out.append(("MSIH $K=3$: highest-variance state", f["smoothed"][int(np.argmax(f["sigma2"]))]))
    f = load("msi_k3")
    if f is not None:
        out.append(("MSI $K=3$: shortest-lived state", f["smoothed"][int(np.argmin(f["duration"]))]))
    f = load("msi") if region == "CISO" else load("msi_tvtp")
    if f is not None:
        hi = int(np.argmax(f["mef"]))
        out.append(("Main model: High-MEF regime", f["smoothed"][hi]))
        out.append(("Main model: Low-MEF regime", f["smoothed"][1 - hi]))
    return out


def region_rows(region):
    df = load_region(region)
    des = build_design(df, form="ecm")
    e = pd.Series(ols_resid(des), index=des.index)
    z = e / (1.4826 * np.median(np.abs(e - np.median(e))))
    spike = (z.abs() > Z_SPIKE).to_numpy()
    kurt = float(((e - e.mean()) ** 4).mean() / e.var(ddof=0) ** 2 - 3)
    near = np.convolve(spike.astype(float), np.ones(2 * WINDOW + 1), "same") - spike    # other spikes within +-WINDOW h
    clustering = float((near[spike] > 0).mean()) if spike.any() else float("nan")
    res = {"n": int(len(e)), "spike_share": float(spike.mean()), "kurtosis": kurt, "clustering": clustering, "states": {}}
    for lab, p in candidate_states(region):
        p = p.reindex(des.index)
        hard = (p.to_numpy() > 0.5)
        if not hard.any():
            continue
        share_state = float(spike[hard].mean())
        res["states"][lab] = {"hours": float(hard.mean()), "spell": spells(hard), "spike_in_state": share_state,
                              "lift": share_state / res["spike_share"] if res["spike_share"] else float("nan"),
                              "spikes_captured": float(hard[spike].mean()) if spike.any() else float("nan")}
    return res


def latex(res):
    cols = [("hours", "Hours (\\%)", 100, ".0f"), ("spell", "Spell (h)", 1, ".1f"),
            ("spike_in_state", "Spikes in state (\\%)", 100, ".1f"), ("lift", "Lift", 1, ".1f"),
            ("spikes_captured", "All spikes in state (\\%)", 100, ".0f")]
    rows = [r"\begin{tabular}{lrrl" + "r" * len(cols) + "}", r"\toprule",
            "Region & Spike hours (\\%) & Kurtosis & State & " + " & ".join(c[1] for c in cols) + r" \\", r"\midrule"]
    for i, r in enumerate(REGIONS):
        o = res[r]
        for j, (lab, v) in enumerate(o["states"].items()):
            head = f"{NAME[r]} & {100 * o['spike_share']:.2f} & {o['kurtosis']:.0f}" if j == 0 else " & & "
            cells = [format(v[k] * m, f) for k, _, m, f in cols]
            rows.append(f"{head} & {lab} & " + " & ".join(cells) + r" \\")
        if i < len(REGIONS) - 1:
            rows.append(r"\addlinespace")
    return "\n".join(rows + [r"\bottomrule", r"\end{tabular}"]) + "\n"


def main():
    res = {r: region_rows(r) for r in REGIONS}
    (ROOT / "output" / "tables" / "spike_diagnostic.json").write_text(json.dumps(res, indent=1))
    (ROOT / "paper" / "tables" / "spike_diag.tex").write_text(latex(res))
    for r, o in res.items():
        print(f"{NAME[r]}: spikes {100 * o['spike_share']:.2f}% of {o['n']} h, excess kurtosis {o['kurtosis']:.0f}, "
              f"{100 * o['clustering']:.0f}% have another spike within {WINDOW} h")
        for lab, v in o["states"].items():
            print(f"   {lab:36s} hours {100 * v['hours']:5.1f}%  spell {v['spell']:5.1f} h  spikes in state "
                  f"{100 * v['spike_in_state']:5.1f}%  lift {v['lift']:5.1f}  captures {100 * v['spikes_captured']:4.0f}% of spikes")


if __name__ == "__main__":
    main()
