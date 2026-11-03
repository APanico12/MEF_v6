"""34_ladder - the ladder of MEF measures: what each step of resolution and what the regimes add to a carbon value.

Six demand-side MEF series, all slopes of dE on dNL (fuel-sum net load, 2019-2025) with the same hour-by-month fixed
effects, so that a step changes one thing only:
  constant        1 slope
  regime          2 slopes, weighted by the smoothed regime probabilities xi_{t|T} of the main model
  band            5 slopes, one per hour band (night, morning, midday, evening, late)
  regime x band   10 slopes, regime-weighted, by hour band
  hour            24 slopes, one per hour of the day
  regime x hour   48 slopes, regime-weighted, by hour of day
and, as benchmarks, the demand-side versions of the two static estimators of Table 4, one slope per hour of the day (24 each):
  US-FE           E_t on NL_t in levels, with hour-by-month fixed effects (Eq. usfe)
  Hawkes          dE_t on dNL_t, no fixed effects (Eq. hawkes)
The carbon value of a profile is C = Y^-1 sum_t MEF_t q_t (t CO2/yr per MW), with the flat, battery and EV profiles of
mef.application.profiles (battery: charge in the 4 lowest-net-load hours of each day, discharge 0.85 in the 4 highest).
All slopes are estimated once on the whole sample, so every rung is in sample and the finer rungs have more parameters:
the values compare what each measure implies for the cost; they do not rank the measures by accuracy. The value of each
calendar year applies the whole-sample slopes to that year's hours. Day-block bootstrap (B draws of whole days; the regime
probabilities are held fixed, as in script 17) for the values and for the four contrasts:
  regime - constant, regime x band - band, regime x hour - hour, hour - constant.
Outputs: output/tables/ladder.json; paper/tables/ladder_A_whole.tex (main text), ladder_A_allyears.tex,
ladder_contrasts.tex and ladder_cost_ev.tex (OS).
Run: python scripts/34_ladder.py [--boot 199] [--regions MISO,PJM,ERCO,US48,CISO]
"""
import argparse
import importlib.util
import json
import time

import joblib
import numpy as np

from mef.application import price_periods, profiles
from mef.data import ROOT, tvtp_driver, load_region
from mef.weighted import slope

_spec = importlib.util.spec_from_file_location("hb", ROOT / "scripts" / "17_hour_bands.py")
hb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hb)

REGIONS = ["MISO", "PJM", "ERCO", "US48", "CISO"]
NAME = {"US48": "Contiguous U.S.", "ERCO": "ERCOT", "CISO": "CAISO (benchmark)"}
RUNGS = ["constant", "regime", "band", "regime_band", "hour", "regime_hour"]
BENCH = ["usfe", "hawkes"]
LABEL = {"aef": "AEF", "usfe": "US-FE", "hawkes": "Hawkes", "constant": "Constant", "regime": "Regime", "band": "Band",
         "regime_band": "Regime $\\times$ band", "hour": "Hour of day", "regime_hour": "Regime $\\times$ hour"}
CONTRASTS = [("regime", "constant"), ("regime_band", "band"), ("regime_hour", "hour"), ("hour", "constant")]
PROFILES = ["battery", "flat", "ev"]
GAS = ("cheap gas", "middle gas", "expensive gas")   # lowest, middle and highest third of z over the whole sample
SEED = 20261022


class Region:
    """Arrays of one region: estimation rows (ok), all model hours, profiles."""

    def __init__(self, r):
        df = hb.with_fuel_sum(load_region(r))
        fit = joblib.load(ROOT / "output" / "models" / f"{r}_{'msi' if r == 'CISO' else 'msi_tvtp'}.joblib")
        xi = fit["smoothed"]
        self.idx = xi.index
        self.xs = xi.to_numpy()
        g = df.loc[self.idx]
        dif = df[["emissions", "net_load_fs"]].diff().loc[self.idx]
        dE, dNL = dif["emissions"].to_numpy(), dif["net_load_fs"].to_numpy()
        self.E, self.NL = g["emissions"].to_numpy(), g["net_load_fs"].to_numpy()
        self.ok = np.isfinite(dE) & np.isfinite(dNL)
        self.hour = g["hour"].to_numpy().astype(int)
        mon = (g["month"].to_numpy() - 1).astype(int)
        self.cell = mon * 24 + self.hour
        self.band = hb.band_index(self.hour)
        self.year = g["year"].to_numpy().astype(int)
        self.days = np.unique(g["local_date"].to_numpy(), return_inverse=True)[1]
        self.dE, self.dNL = dE, dNL
        prof = profiles(df, col=hb.NL).loc[self.idx]
        self.q = {p: prof[p].to_numpy() for p in PROFILES}
        self.aef = (g["emissions"] / g["net_gen"]).to_numpy()
        self.n = len(self.idx)
        self.years = self.n / 8766.0
        o = self.ok
        self.o = o
        self.mask_band = [o & (self.band == j) for j in range(len(hb.BANDS))]
        self.mask_hour = [o & (self.hour == h) for h in range(24)]
        per = price_periods(df, tvtp_driver(df), middle=True)
        self.gas = {p: per[p].reindex(self.idx).fillna(False).to_numpy() for p in GAS}

    def slopes(self, w):
        """All rung slopes with observation weights w (length n; 0 outside the sample)."""
        o, cell, dE, dNL, xs = self.o, self.cell, self.dE, self.dNL, self.xs
        s = {"constant": slope(dE[o], dNL[o], w[o], cell[o])}
        s["usfe"] = np.array([slope(self.E[m], self.NL[m], w[m], cell[m]) for m in self.mask_hour])
        s["hawkes"] = np.array([slope(dE[m], dNL[m], w[m]) for m in self.mask_hour])
        s["regime"] = np.array([slope(dE[o], dNL[o], (w * xs[:, k])[o], cell[o]) for k in range(2)])
        s["band"] = np.array([slope(dE[m], dNL[m], w[m], cell[m]) for m in self.mask_band])
        s["regime_band"] = np.array([[slope(dE[m], dNL[m], (w * xs[:, k])[m], cell[m]) for k in range(2)]
                                     for m in self.mask_band])
        s["hour"] = np.array([slope(dE[m], dNL[m], w[m], cell[m]) for m in self.mask_hour])
        s["regime_hour"] = np.array([[slope(dE[m], dNL[m], (w * xs[:, k])[m], cell[m]) for k in range(2)]
                                     for m in self.mask_hour])
        return s

    def series(self, s):
        """Hourly MEF series (t/MWh) of every rung from the slopes s."""
        xs = self.xs
        return {"constant": np.full(self.n, s["constant"]), "usfe": s["usfe"][self.hour],
                "hawkes": s["hawkes"][self.hour], "regime": xs @ s["regime"],
                "band": s["band"][self.band], "regime_band": (xs * s["regime_band"][self.band]).sum(1),
                "hour": s["hour"][self.hour], "regime_hour": (xs * s["regime_hour"][self.hour]).sum(1),
                "aef": self.aef}

    def values(self, ser):
        """Carbon value (t/yr per MW) of each profile under each series, whole sample."""
        return {p: {k: float(v @ self.q[p] / self.years) for k, v in ser.items()} for p in PROFILES}

    def values_by_year(self, ser):
        out = {}
        for y in np.unique(self.year):
            m = self.year == y
            yrs = m.sum() / 8766.0
            out[int(y)] = {p: {k: float(v[m] @ self.q[p][m] / yrs) for k, v in ser.items()} for p in PROFILES}
        return out

    def gas_by_year(self, ser):
        """Regime minus constant battery cost (t/yr per MW) in the hours of each gas-price third of each year, and the mean
        High-MEF probability on the battery's charging and discharging hours there. The three thirds add up to the
        year's regime-minus-constant value only up to the scaling: each third is annualised on its own hours, as if that
        gas price lasted the whole year (the definition of Panel B of the main text). The thirds are those of the whole
        sample, so a year can have few hours in one."""
        q = self.q["battery"]
        d = (ser["regime"] - ser["constant"]) * q
        out = {}
        for y in np.unique(self.year):
            m = self.year == y
            out[int(y)] = {}
            for p in GAS:
                g = m & self.gas[p]
                ch, dis = g & (q > 0), g & (q < 0)
                out[int(y)][p] = {"diff": float(d[g].sum() / (g.sum() / 8766.0)) if g.any() else float("nan"),
                                  "hours": int(g.sum()),
                                  "xi_charge": float(self.xs[ch, 1].mean()) if ch.any() else float("nan"),
                                  "xi_discharge": float(self.xs[dis, 1].mean()) if dis.any() else float("nan")}
        return out

    def extra_whole(self, ser):
        """Whole-sample hour-of-day MEF of the battery's charging and discharging hours and share of charging at night."""
        q = self.q["battery"]
        ch, dis = q > 0, q < 0
        return {"m_charge": float(ser["hour"][ch].mean()), "m_discharge": float(ser["hour"][dis].mean()),
                "night": float(100 * (ch & (self.band == 0)).sum() / ch.sum())}

    def gas_whole(self, ser):
        """As gas_by_year, for the whole sample: the three thirds add up to the whole-sample regime-minus-constant value."""
        q = self.q["battery"]
        d = (ser["regime"] - ser["constant"]) * q
        out = {}
        for p in GAS:
            g = self.gas[p]
            ch, dis = g & (q > 0), g & (q < 0)
            out[p] = {"diff": float(d[g].sum() / (g.sum() / 8766.0)), "hours": int(g.sum()),
                      "xi_charge": float(self.xs[ch, 1].mean()) if ch.any() else float("nan"),
                      "xi_discharge": float(self.xs[dis, 1].mean()) if dis.any() else float("nan")}
        return out

    def extra_by_year(self, ser):
        """Hour-of-day MEF of the battery's charging and discharging hours and the share of its charging at night."""
        out = {}
        q = self.q["battery"]
        for y in np.unique(self.year):
            m = self.year == y
            ch, dis = m & (q > 0), m & (q < 0)
            out[int(y)] = {"m_charge": float(ser["hour"][ch].mean()), "m_discharge": float(ser["hour"][dis].mean()),
                           "night": float(100 * (ch & (self.band == 0)).sum() / ch.sum())}
        return out


def run_region(r, B, rng):
    R = Region(r)
    t0 = time.time()
    s = R.slopes(np.ones(R.n))
    ser = R.series(s)
    est = R.values(ser)
    by_year = R.values_by_year(ser)
    draws = {p: {k: [] for k in ser} for p in PROFILES}
    dy = {y: {p: {k: [] for k in ser} for p in PROFILES} for y in by_year}
    gas_pt = R.gas_by_year(ser)
    gas_all = R.gas_whole(ser)
    dga = {p: [] for p in GAS}
    dg = {y: {p: [] for p in GAS} for y in by_year}
    nday = R.days.max() + 1
    for _ in range(B):
        w = np.bincount(rng.integers(0, nday, nday), minlength=nday)[R.days].astype(float)
        sb = R.series(R.slopes(w))
        v, vy = R.values(sb), R.values_by_year(sb)
        for y, gy in R.gas_by_year(sb).items():
            for p in GAS:
                dg[y][p].append(gy[p]["diff"])
        for p, gw in R.gas_whole(sb).items():
            dga[p].append(gw["diff"])
        for p in PROFILES:
            for k in ser:
                draws[p][k].append(v[p][k])
                for y in dy:
                    dy[y][p][k].append(vy[y][p][k])
    out = {"slopes": {k: np.asarray(v).tolist() for k, v in s.items()}, "values": est, "by_year": by_year,
           "extra": R.extra_whole(ser), "gas": gas_all,
           "gas_ci": {p: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))] for p, a in dga.items()}
           if B else {},
           "by_year_extra": R.extra_by_year(ser), "by_year_gas": gas_pt,
           "by_year_gas_ci": {y: {p: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
                                  for p, a in dg[y].items()} for y in dg} if B else {},
           "by_year_ci": {y: {p: {k: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
                                  for k, a in dy[y][p].items()} for p in PROFILES} for y in dy} if B else {},
           "boot": B, "ci": {}, "contrast": {}}
    for p in PROFILES:
        out["ci"][p] = {k: [float(np.percentile(draws[p][k], 2.5)), float(np.percentile(draws[p][k], 97.5))]
                        for k in RUNGS + BENCH} if B else {}
        out["contrast"][p] = {}
        for a, b in CONTRASTS:
            point = est[p][a] - est[p][b]
            rel = 100 * point / est[p][b]
            if B:
                dd = np.asarray(draws[p][a]) - np.asarray(draws[p][b])
                rr = 100 * dd / np.asarray(draws[p][b])
                ci, cir = [float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))], \
                          [float(np.percentile(rr, 2.5)), float(np.percentile(rr, 97.5))]
            else:
                ci = cir = [float("nan")] * 2
            out["contrast"][p][f"{a}-{b}"] = {"diff": float(point), "diff_ci": ci, "pct": float(rel), "pct_ci": cir}
    print(f"{r}: {time.time() - t0:.0f}s, battery " + ", ".join(f"{k} {est['battery'][k]:.0f}" for k in ["aef"] + RUNGS),
          flush=True)
    return out


def n0(v):
    return f"{v:,.0f}".replace("-", "$-$")


def pct(c):
    lo, hi = c["pct_ci"]
    return f"{c['pct']:+.1f} [{lo:+.1f}, {hi:+.1f}]".replace("-", "$-$")


def latex_cost(res, prof):
    lines = [r"\begin{tabular}{lrrrrrrrrr}", r"\toprule",
             r"Region & AEF & Constant & Regime & Band & Regime $\times$ band & US-FE & Hawkes & Hour of day & "
             r"Regime $\times$ hour \\",
             r" & & (1) & (2) & (5) & (10) & (24) & (24) & (24) & (48) \\", r"\midrule"]
    for r, o in res.items():
        v = o["values"][prof]
        lines.append(f"{NAME.get(r, r)} & " + " & ".join(n0(v[k]) for k in ["aef"] + RUNGS[:4] + BENCH + RUNGS[4:]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def latex_contrasts(res, prof="battery"):
    lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
             r"Region & Regime vs.\ constant & Regime $\times$ band vs.\ band & Regime $\times$ hour vs.\ hour & "
             r"Hour vs.\ constant \\", r"\midrule"]
    for r, o in res.items():
        c = o["contrast"][prof]
        lines.append(f"{NAME.get(r, r)} & " + " & ".join(pct(c[f"{a}-{b}"]) for a, b in CONTRASTS) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def _cell(o, y, k, prof="battery", ci=True):
    v = o["by_year"][y][prof][k]
    if not ci or not o["by_year_ci"]:
        return n0(v)
    lo, hi = o["by_year_ci"][y][prof][k]
    return f"{n0(v)} [{n0(lo)}, {n0(hi)}]"


def _panel_a_rows(res, y):
    rows = []
    for r, o in res.items():
        e = o["by_year_extra"][y]
        rows.append(f"{NAME.get(r, r)} & {_cell(o, y, 'aef', ci=False)} & {_cell(o, y, 'constant', ci=False)} & "
                    f"{_cell(o, y, 'regime', ci=False)} & {_cell(o, y, 'band')} & {_cell(o, y, 'regime_band')} & "
                    f"{_cell(o, y, 'usfe', ci=False)} & {_cell(o, y, 'hawkes', ci=False)} & "
                    f"{_cell(o, y, 'hour')} & {_cell(o, y, 'regime_hour')} & {e['m_charge']:.3f} & "
                    f"{e['m_discharge']:.3f} & {e['night']:.0f} \\\\")
    return rows


_HEAD_A = [r"\begin{tabular}{lrrrrrrrrrrrr}", r"\toprule",
           r" & & \multicolumn{2}{c}{No clock} & \multicolumn{2}{c}{Five bands} & "
           r"\multicolumn{4}{c}{Hour of day} & \multicolumn{2}{c}{Hour-of-day MEF (t/MWh)} & Charging \\",
           r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-10}\cmidrule(lr){11-12}",
           r"Region & AEF & Constant & Regime & Band & Regime $\times$ band & US-FE & Hawkes & Hour & Hour + regime & "
           r"Charging & Discharging & at night (\%) \\", r"\midrule"]


def latex_panel_a(res, years):
    """Panel A for the given years: the battery's carbon cost (t CO2/yr per MW) under the AEF, the two static benchmarks and the six
    measures, in pairs without and with the regimes (Constant/Regime, Band/Regime x band, Hour/Hour + regime), 95% day-block bootstrap
    intervals for the four measures with the most slopes, the hour-of-day MEF of the charging and discharging hours and
    the share of charging at night. Whole-sample slopes applied to that year's hours."""
    lines = list(_HEAD_A)
    for i, y in enumerate(years):
        if len(years) > 1:
            lines += ([r"\midrule"] if i else []) + [rf"\multicolumn{{13}}{{l}}{{\textbf{{{y}}}}} \\"]
        lines += _panel_a_rows(res, y)
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def latex_panel_a_whole(res):
    """Panel A for the whole sample 2019-2025, in the layout of latex_panel_a."""
    lines = list(_HEAD_A)
    for r, o in res.items():
        v, ci, e = o["values"]["battery"], o["ci"]["battery"], o["extra"]

        def c(k, with_ci):
            if not with_ci or not ci:
                return n0(v[k])
            return f"{n0(v[k])} [{n0(ci[k][0])}, {n0(ci[k][1])}]"

        lines.append(f"{NAME.get(r, r)} & {n0(v['aef'])} & {n0(v['constant'])} & {n0(v['regime'])} & {c('band', 1)} & "
                     f"{c('regime_band', 1)} & {c('usfe', 1)} & {c('hawkes', 1)} & {c('hour', 1)} & {c('regime_hour', 1)} & "
                     f"{e['m_charge']:.3f} & {e['m_discharge']:.3f} & {e['night']:.0f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=199)
    ap.add_argument("--regions", default=",".join(REGIONS))
    a = ap.parse_args()
    res = {}
    for i, r in enumerate(a.regions.split(",")):
        res[r] = run_region(r, a.boot, np.random.default_rng(SEED + i))
    tag = "" if a.boot >= 99 else "_test"
    (ROOT / "output" / "tables" / f"ladder{tag}.json").write_text(json.dumps(res, indent=1))
    if not tag:
        t = ROOT / "paper" / "tables"
        years = [int(y) for y in next(iter(res.values()))["by_year"]]
        (t / "ladder_A_whole.tex").write_text(latex_panel_a_whole(res))
        (t / "ladder_A_allyears.tex").write_text(latex_panel_a(res, years))
        (t / "ladder_contrasts.tex").write_text(latex_contrasts(res))
        (t / "ladder_cost_ev.tex").write_text(latex_cost(res, "ev"))


if __name__ == "__main__":
    main()
