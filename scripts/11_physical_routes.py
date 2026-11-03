"""11_physical_routes - the marginal coal share by four routes and where a load shock goes (v4 Sections 5 and 7).

For each region and each regime of the main model (smoothed probabilities as weights):
  1. Four routes to the coal share of the marginal fossil MWh that use only metered generation, against the MS-ARX
     slope s_k = (beta_k - theta_gas) / (theta_coal - theta_gas): OLS of dC on dG; IV of dC on dG with the load change
     as instrument; IV with the wind+solar change; IV with the net-load change (v3's s~_k).
  2. Where a load shock goes: WLS slopes of every source (coal, gas, oil, nuclear, hydro, wind, solar, geothermal,
     other incl. storage, EIA's generation discrepancy, net imports) on the load change; they add up to one.
  3. Up- and down-ramps (load-instrumented coal share and fossil pass-through) and coal headroom (exploratory).
Load: the fuel-sum load, sum of fuel-type generation + metered net imports ("load_fuelsum"), which satisfies the balancing
identity by construction; the same results with EIA's reported demand ("demand"), which in PJM and CISO does not
reconcile with generation and interchange hour by hour, are kept in routes.json ("reported"). Variants: hour-by-month
fixed effects (main) and none. Uncertainty: day-block bootstrap (whole local days, probabilities fixed).
Outputs: output/tables/routes.{json,tex}, demand_shock.tex, si/routes_nofe.tex, si/updown_headroom.tex.

Run: python scripts/11_physical_routes.py [--boot 199]
"""
import argparse
import json

import joblib
import numpy as np
import pandas as pd

from mef.data import ROOT, load_region
from mef.identity import bounds

REGIONS = ["MISO", "PJM", "ERCO", "US48", "CISO"]
LABEL = {"MISO": "MISO", "PJM": "PJM", "ERCO": "ERCOT", "US48": "Contiguous U.S.", "CISO": "CAISO (benchmark)"}
SOURCES = ["coal", "gas", "oil", "nuclear", "hydro", "wind", "solar", "geothermal", "other"]
TABLES = ROOT / "output" / "tables"
LOADS = {"supply": ("load_fuelsum", "net_load_fuelsum"), "reported": ("demand", "net_load")}


def main_fit(region):
    name = "msi" if region == "CISO" else "msi_tvtp"      # the paper's main model per region
    return joblib.load(ROOT / "output" / "models" / f"{region}_{name}.joblib")


def frame(df, idx, load):
    """Hourly first differences aligned to the model's hours; D is the load measure."""
    lcol, nlcol = LOADS[load]
    d = pd.DataFrame(index=df.index)
    d["D"] = df[lcol]
    d["NL"] = df[nlcol]
    d["E"] = df["emissions"]
    d["Ecg"] = df["em_coal"] + df["em_gas"]
    d["G"] = df["gen_cg"]
    for s in SOURCES:
        d[s] = df[f"gen_{s}"]
    d["VRE"] = df["gen_wind"] + df["gen_solar"]
    if load == "supply":                               # fuel-sum load = sum of fuels - interchange: no discrepancy term
        d["discrepancy"] = 0.0
        d["imports"] = -df["interchange"]              # metered net imports
    else:                                              # EIA's reported demand: the residual absorbs the inconsistency
        d["discrepancy"] = df["net_gen"] - df[[f"gen_{s}" for s in SOURCES]].sum(axis=1)
        d["imports"] = df[lcol] - df["net_gen"]
    dd = d.diff().loc[idx]
    dd["fe"] = (df.loc[idx, "month"].to_numpy() - 1) * 24 + df.loc[idx, "hour"].to_numpy()
    dd["day"] = pd.factorize(df.loc[idx, "local_date"])[0]
    return dd.dropna()


def demean(X, w, g, ng):
    """Weighted within transformation by group g (columns of X)."""
    sw = np.bincount(g, weights=w, minlength=ng)
    out = np.empty_like(X)
    for j in range(X.shape[1]):
        m = np.bincount(g, weights=w * X[:, j], minlength=ng) / np.maximum(sw, 1e-300)
        out[:, j] = X[:, j] - m[g]
    return out


class Slopes:
    """WLS and IV slopes with weights w, optionally after a weighted within transformation."""

    def __init__(self, dd, cols, fe):
        self.X = dd[cols].to_numpy(float)
        self.g = dd["fe"].to_numpy(int)
        self.ng = self.g.max() + 1
        self.fe = fe
        self.c = {c: i for i, c in enumerate(cols)}

    def run(self, w):
        X = demean(self.X, w, self.g, self.ng) if self.fe else self.X - np.average(self.X, axis=0, weights=w)
        c = self.c

        def cov(a, b):
            return np.sum(w * X[:, c[a]] * X[:, c[b]])

        r = {}
        vD = cov("D", "D")
        for s in SOURCES + ["discrepancy", "imports", "E", "Ecg", "G"]:
            r[f"rho_{s}"] = cov(s, "D") / vD                      # response to a load shock
        r["mef_D"] = r["rho_E"]                                   # in-region demand-side MEF (E2)
        r["mef_acct_ivD"] = cov("Ecg", "D") / cov("G", "D")
        r["s_ivD"] = cov("coal", "D") / cov("G", "D")
        r["s_ivVRE"] = cov("coal", "VRE") / cov("G", "VRE")
        r["s_ivNL"] = cov("coal", "NL") / cov("G", "NL")
        r["s_ols"] = cov("coal", "G") / cov("G", "G")
        r["adding_up"] = sum(r[f"rho_{s}"] for s in SOURCES + ["discrepancy", "imports"])
        return r


COLS = ["D", "NL", "E", "Ecg", "G", "VRE"] + SOURCES + ["discrepancy", "imports"]


def updown(dd, w, fe):
    out = {}
    for lab, m in [("up", dd["D"].to_numpy() > 0), ("down", dd["D"].to_numpy() < 0)]:
        r = Slopes(dd, COLS, fe).run(w * m)
        out[lab] = {"s_ivD": r["s_ivD"], "rho_G": r["rho_G"]}
    return out


def region_results(region, B, rng, load):
    df = load_region(region)
    fit = main_fit(region)
    xi = fit["smoothed"]
    dd = frame(df, xi.index, load)
    W = xi.loc[dd.index].to_numpy()
    lo, hi = bounds(df)
    beta = np.asarray(fit["mef"])
    days = dd["day"].to_numpy()
    nd = days.max() + 1
    res = {"theta_gas": lo, "theta_coal": hi, "beta": beta.tolist(), "s_msarx": ((beta - lo) / (hi - lo)).tolist(),
           "T": len(dd)}
    for fe in (True, False):
        S = Slopes(dd, COLS, fe)
        key = "fe" if fe else "nofe"
        wsets = {"static": np.ones(len(dd)), "low": W[:, 0], "high": W[:, 1]}
        point = {lab: S.run(w) for lab, w in wsets.items()}
        boot = {lab: [] for lab in wsets}
        for _ in range(B):
            mult = np.bincount(rng.integers(0, nd, nd), minlength=nd)[days].astype(float)
            for lab, w in wsets.items():
                boot[lab].append(S.run(w * mult))
        se = {lab: pd.DataFrame(boot[lab]).std().to_dict() for lab in wsets}
        bl, bh = pd.DataFrame(boot["low"]), pd.DataFrame(boot["high"])
        gaps = {lab: {"ivD_minus_ivVRE": [point[lab]["s_ivD"] - point[lab]["s_ivVRE"], float((bt["s_ivD"] - bt["s_ivVRE"]).std())]}
                for lab, bt in [("low", bl), ("high", bh)]}
        contrast = {q: {"point": point["high"][q] - point["low"][q], "se": float((bh[q] - bl[q]).std())}
                    for q in ["s_ivD", "s_ivVRE", "s_ivNL", "s_ols", "mef_D", "rho_G", "rho_imports"]}
        res[key] = {"point": point, "se": se, "invariance_gaps": gaps, "contrast": contrast,
                    "updown": {lab: updown(dd, w, fe) for lab, w in wsets.items()}}
    C = df["gen_coal"]
    head = (1 - C.shift(1) / C.shift(1).rolling(168, min_periods=24).max()).loc[dd.index].to_numpy()
    ok = np.isfinite(head)
    res["coal_headroom"] = {lab: float(np.average(head[ok], weights=w[ok])) for lab, w in [("low", W[:, 0]), ("high", W[:, 1])]}
    return res


def _cell(p, s, q, se=True):
    v = p[q]
    return f"{v:.2f}".replace("-0.00", "0.00") + (f" ({s[q]:.3f})" if se else "")


def table_routes(res, key):
    rows = [r"\begin{tabular}{llccccc}", r"\toprule",
            r" & & \multicolumn{5}{c}{Coal share of the marginal fossil MWh} \\", r"\cmidrule(lr){3-7}",
            r"Region & Regime & Regime MEF $s_k$ & OLS & Load IV & Wind+solar IV & Net-load IV \\", r"\midrule"]
    for i, r in enumerate(REGIONS):
        o = res[r]
        for j, lab in enumerate(["low", "high"]):
            p, s = o[key]["point"][lab], o[key]["se"][lab]
            rows.append(f"{LABEL[r] if j == 0 else ''} & {'Low-MEF' if j == 0 else 'High-MEF'} & "
                        f"{o['s_msarx'][j]:.2f}".replace("-0.00", "0.00") + " & " +
                        " & ".join(_cell(p, s, q) for q in ["s_ols", "s_ivD", "s_ivVRE", "s_ivNL"]) + r" \\")
        if i < len(REGIONS) - 1:
            rows.append(r"\addlinespace")
    rows += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(rows) + "\n"


def table_shock(res, key="fe"):
    rows = [r"\begin{tabular}{llrrrrrrrr}", r"\toprule",
            r" & & \multicolumn{7}{c}{Share of a load shock met by} & \\", r"\cmidrule(lr){3-9}",
            r"Region & Regime & Coal & Gas & Hydro & Wind+solar & Net imports & EIA discrepancy & Other & Demand MEF (t/MWh) \\", r"\midrule"]
    for i, r in enumerate(REGIONS):
        for j, lab in enumerate(["low", "high"]):
            p, s = res[r][key]["point"][lab], res[r][key]["se"][lab]
            other = 1 - sum(p[f"rho_{q}"] for q in ["coal", "gas", "hydro", "wind", "solar", "imports", "discrepancy"])
            vals = [p["rho_coal"], p["rho_gas"], p["rho_hydro"], p["rho_wind"] + p["rho_solar"], p["rho_imports"],
                    p["rho_discrepancy"], other]
            rows.append(f"{LABEL[r] if j == 0 else ''} & {'Low-MEF' if j == 0 else 'High-MEF'} & " +
                        " & ".join(f"{v:.2f}".replace("-0.00", "0.00") for v in vals) +
                        f" & {p['mef_D']:.3f} ({s['mef_D']:.3f}) \\\\")
        if i < len(REGIONS) - 1:
            rows.append(r"\addlinespace")
    rows += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(rows) + "\n"


def table_updown(res):
    rows = [r"\begin{tabular}{llrrrrr}", r"\toprule",
            r" & & \multicolumn{2}{c}{Coal share (load IV)} & \multicolumn{2}{c}{Fossil response share} & Coal \\",
            r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
            r"Region & Regime & Up-ramps & Down-ramps & Up-ramps & Down-ramps & headroom \\", r"\midrule"]
    for i, r in enumerate(REGIONS):
        for j, lab in enumerate(["low", "high"]):
            u = res[r]["fe"]["updown"][lab]
            hr = res[r]["coal_headroom"][lab] if r != "CISO" else float("nan")
            rows.append(f"{LABEL[r] if j == 0 else ''} & {'Low-MEF' if j == 0 else 'High-MEF'} & {u['up']['s_ivD']:.2f} & "
                        f"{u['down']['s_ivD']:.2f} & {u['up']['rho_G']:.2f} & {u['down']['rho_G']:.2f} & "
                        + (f"{hr:.2f}" if np.isfinite(hr) else "--") + r" \\")
        if i < len(REGIONS) - 1:
            rows.append(r"\addlinespace")
    rows += [r"\bottomrule", r"\end{tabular}"]
    return ("\n".join(rows) + "\n").replace("-0.00", "0.00")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=199)
    a = ap.parse_args()
    (TABLES / "si").mkdir(parents=True, exist_ok=True)
    out = {}
    for load in ["supply", "reported"]:
        rng = np.random.default_rng(20261016)
        out[load] = {r: region_results(r, a.boot, rng, load) for r in REGIONS}
        for r in REGIONS:
            p = out[load][r]["fe"]["point"]
            print(f"{load:8s} {r:5s} s_k {np.round(out[load][r]['s_msarx'], 3).tolist()} | load IV {p['low']['s_ivD']:.3f}/"
                  f"{p['high']['s_ivD']:.3f} | VRE IV {p['low']['s_ivVRE']:.3f}/{p['high']['s_ivVRE']:.3f} | imports "
                  f"{p['low']['rho_imports']:.3f}/{p['high']['rho_imports']:.3f} | E2 {p['low']['mef_D']:.3f}/{p['high']['mef_D']:.3f}"
                  f" | adding-up {p['static']['adding_up']:.4f}", flush=True)
    with open(TABLES / "routes.json", "w") as f:
        json.dump(out, f, indent=1, default=float)
    sup = out["supply"]
    (TABLES / "routes.tex").write_text(table_routes(sup, "fe"))
    (TABLES / "demand_shock.tex").write_text(table_shock(sup, "fe"))
    (TABLES / "si" / "routes_nofe.tex").write_text(table_routes(sup, "nofe"))
    (TABLES / "si" / "updown_headroom.tex").write_text(table_updown(sup))
    print("wrote routes.{json,tex}, demand_shock.tex and SI tables")


if __name__ == "__main__":
    main()
