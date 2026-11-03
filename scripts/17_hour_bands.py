"""17_hour_bands - hour-of-day marginal emissions without the regime model, and helper functions (band_index, diurnal_truths,
with_fuel_sum, boot) that script 34 loads for the battery application (and, through 34, script 28).

Carbon values of the three v4 profiles (flat load, battery, EV charging; t/yr per MW, 2019-2025) under T0 (regime demand
MEF), T1 (one slope of dE on dNL per hour of the day, month FE) and T2 (regime-weighted slopes by regime and hour band,
hour-by-month FE), with the static MEF and the AEF, all on the change in fuel-sum net load NL (fuel-type generation + net
imports - wind - solar). T1 and T2 with day-block bootstrap intervals (B = 199).
Each region has its own random stream.
Output: output/tables/hour_bands.json (E_profiles).
Run: python scripts/17_hour_bands.py
"""
import json

import joblib
import numpy as np
import pandas as pd

from mef.application import demand_side_mefs, profiles
from mef.data import ROOT, load_region
from mef.weighted import slope

FUELS = ["coal", "gas", "oil", "nuclear", "hydro", "wind", "solar", "geothermal", "other"]
BANDS = {"night 00-05": range(0, 6), "morning 06-09": range(6, 10), "midday 10-15": range(10, 16),
         "evening 16-21": range(16, 22), "late 22-23": range(22, 24)}
REGIONS = ["ERCO", "CISO", "MISO", "PJM", "US48"]
B = 199
NL = "net_load_fuelsum"
SEED = 20261016


def band_index(hour):
    band = np.zeros(len(hour), int)
    for j, h in enumerate(BANDS.values()):
        band[np.isin(hour, list(h))] = j
    return band


def diurnal_truths(dE, dNL, ok, hour, mon, xw, w):
    """T1: one slope of dE on dNL per hour of the day (month FE); T2: regime-weighted slopes by regime and hour band
    (hour-by-month FE). Returns the hourly truths."""
    band, cell = band_index(hour), mon * 24 + hour
    e1 = np.zeros(24)
    for h in range(24):
        m = ok & (hour == h)
        e1[h] = slope(dE[m], dNL[m], w[m], mon[m])
    e2 = np.zeros((len(BANDS), 2))
    for j in range(len(BANDS)):
        m = ok & (band == j)
        for k in range(2):
            e2[j, k] = slope(dE[m], dNL[m], w[m] * xw[m, k], cell[m])
    return e1[hour], (xw * e2[band]).sum(1)


def with_fuel_sum(df):
    df = df.assign(load_fs=df[[f"gen_{f}" for f in FUELS]].sum(axis=1) - df["interchange"])
    return df.assign(net_load_fs=df["load_fs"] - df["gen_wind"] - df["gen_solar"])


def draw_weights(days, rng):
    nd = days.max() + 1
    return np.bincount(rng.integers(0, nd, nd), minlength=nd)[days].astype(float)


def boot(est_fn, days, rng):
    """Point estimate and day-block bootstrap draws of a dict-valued statistic est_fn(w)."""
    est = est_fn(np.ones(len(days)))
    draws = {k: [] for k in est}
    for _ in range(B):
        for k, v in est_fn(draw_weights(days, rng)).items():
            draws[k].append(v)
    return est, {k: np.array(v) for k, v in draws.items()}


def part_e(r, rng):
    df = with_fuel_sum(load_region(r))
    fit = joblib.load(ROOT / "output" / "models" / f"{r}_{'msi' if r == 'CISO' else 'msi_tvtp'}.joblib")
    xi_s = fit["smoothed"]
    idx = xi_s.index
    xs = xi_s.to_numpy()
    dsm = demand_side_mefs(df, {"smoothed": xi_s}, col=NL)
    t0 = xs @ dsm["beta"]
    g = df.loc[idx]
    aef = (g["emissions"] / g["net_gen"]).to_numpy()
    prof = profiles(df, col=NL).loc[idx]
    years = len(idx) / 8766.0
    dif = df[["emissions", "net_load_fs"]].diff().loc[idx]
    dE, dNL = dif["emissions"].to_numpy(), dif["net_load_fs"].to_numpy()
    ok = np.isfinite(dE) & np.isfinite(dNL)
    hour, mon = g["hour"].to_numpy(), (g["month"].to_numpy() - 1).astype(int)
    days = pd.factorize(g["local_date"])[0]
    dls = {pn: prof[pn].to_numpy() for pn in ["flat", "battery", "ev"]}

    def effects(w):
        T1, T2 = diurnal_truths(dE, dNL, ok, hour, mon, xs, w)
        return {f"{pn}|{t}": float((w * T) @ dl / years) for pn, dl in dls.items() for t, T in (("T1", T1), ("T2", T2))}

    est, draws = boot(effects, days, rng)
    res = {}
    for pn, dl in dls.items():
        res[pn] = {"T0": float(t0 @ dl / years), "static": float(dsm["static"] * dl.sum() / years), "AEF": float(aef @ dl / years)}
        for t in ["T1", "T2"]:
            res[pn][t] = [est[f"{pn}|{t}"]] + np.percentile(draws[f"{pn}|{t}"], [2.5, 97.5]).tolist()
    return res


def main():
    path = ROOT / "output" / "tables" / "hour_bands.json"
    out = {"E_profiles": {}}
    for i, r in enumerate(REGIONS):
        out["E_profiles"][r] = part_e(r, np.random.default_rng([SEED, ord("E"), i]))
        print(f"{r} done", flush=True)
    path.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
