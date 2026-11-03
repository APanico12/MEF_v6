"""28_battery_gas_levels - the battery's carbon cost under the AEF, the hour-of-day MEF and the hour + regime MEF, by gas price.

Replaces the six-measure table of Section 6.1 by one short table: what the carbon value does when the AEF is replaced by
a (hour-of-day) MEF, what the regimes add to that MEF, and how each changes between cheap and expensive gas.
Same battery, profile, slopes, regime probabilities and gas thirds as scripts 34 and 20 (the Region class of script 34):
a 1 MW/4 MWh battery, 85% round trip, charging in the four lowest-net-load hours of each day and discharging in the four
highest; fuel-sum net load; slopes of dE on dNL estimated once on the whole sample with hour-by-month fixed effects.
Cost C = Y^-1 sum_t MEF_t q_t (t CO2/yr per MW), where Y is the number of years of the period's own hours: each gas third
(lowest and highest third of z over the whole sample) is annualised on its own hours, as if that price lasted all year.
Measures: aef (hourly emissions over net generation), aef_hour (its mean at each hour of the day, 24 values), hour (one
slope per hour of day), regime_hour (hour + regime).
Intervals: day-block bootstrap of the slopes (regime probabilities held fixed); the AEF has no estimated slope, so it
has no interval.
Outputs: output/tables/battery_gas_levels.json; paper/tables/battery_gas_levels.tex (main text).
Run: python scripts/28_battery_gas_levels.py [--boot 199] [--regions MISO,PJM,ERCO,US48,CISO]
"""
import argparse
import importlib.util
import json
import time

import numpy as np

from mef.data import ROOT

_spec = importlib.util.spec_from_file_location("ladder", ROOT / "scripts" / "34_ladder.py")
ladder = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ladder)

REGIONS = ladder.REGIONS
NAME = ladder.NAME
SEED = ladder.SEED + 1000
MEASURES = ("aef", "aef_hour", "hour", "regime_hour")
LABEL = {"aef": "AEF", "aef_hour": "AEF x hours", "hour": "Hour-of-day MEF", "regime_hour": "Hour + regime MEF", "regime": "Regime effect"}
PERIODS = ("all", "cheap gas", "expensive gas")
SHOWN = ("aef_hour", "hour", "regime_hour")   # the columns of the table (the hourly AEF is computed but not shown)


def costs(R, ser):
    """Battery cost (t/yr per MW) of each measure in each period, plus the two contrasts, from hourly series ser."""
    q = R.q["battery"]
    ser = dict(ser)
    aef_h = np.array([R.aef[R.hour == h].mean() for h in range(24)])   # mean hourly AEF at each hour of the day
    ser["aef_hour"] = aef_h[R.hour]
    out = {}
    for per in PERIODS:
        m = np.ones(R.n, bool) if per == "all" else R.gas[per]
        yrs = m.sum() / 8766.0
        out[per] = {k: float(ser[k][m] @ q[m] / yrs) for k in MEASURES}
        out[per]["regime"] = out[per]["regime_hour"] - out[per]["hour"]
        out[per]["mef"] = out[per]["hour"] - out[per]["aef"]
    return out


def run_region(r, B, rng):
    R = ladder.Region(r)
    t0 = time.time()
    est = costs(R, R.series(R.slopes(np.ones(R.n))))
    hours = {per: int(R.n if per == "all" else R.gas[per].sum()) for per in PERIODS}
    nday = R.days.max() + 1
    draws = []
    for _ in range(B):
        w = np.bincount(rng.integers(0, nday, nday), minlength=nday)[R.days].astype(float)
        draws.append(costs(R, R.series(R.slopes(w))))
    keys = list(MEASURES) + ["regime", "mef"]
    ci = {per: {k: [float(np.percentile([d[per][k] for d in draws], 2.5)),
                    float(np.percentile([d[per][k] for d in draws], 97.5))] for k in keys} for per in PERIODS} if B else {}
    grad = {k: est["expensive gas"][k] - est["cheap gas"][k] for k in keys}
    grad_ci = {k: [float(np.percentile([d["expensive gas"][k] - d["cheap gas"][k] for d in draws], 2.5)),
                   float(np.percentile([d["expensive gas"][k] - d["cheap gas"][k] for d in draws], 97.5))]
               for k in keys} if B else {}
    print(f"{r}: {time.time() - t0:.0f}s  " + "  ".join(
        f"{per}: " + "/".join(f"{est[per][k]:.0f}" for k in MEASURES) for per in PERIODS), flush=True)
    return {"est": est, "ci": ci, "gradient": grad, "gradient_ci": grad_ci, "hours": hours, "boot": B}


def cell(v, c=None, signed=False):
    s = f"{v:+,.0f}" if signed else f"{v:,.0f}"
    if c is not None:
        s += f" [{c[0]:+,.0f}, {c[1]:+,.0f}]" if signed else f" [{c[0]:,.0f}, {c[1]:,.0f}]"
    return s.replace("-", "$-$")


def latex(res, regions=REGIONS):
    """Rows: region and period (all hours, cheap gas, expensive gas); columns: the cost under the AEF, the hour-of-day MEF
    (MEF x hours) and the hour + regime MEF (MEF x hours x regimes). Point estimates only; the bootstrap intervals
    are in the json."""
    rows = [r"\begin{tabular}{llrrr}", r"\toprule",
            r" & & \multicolumn{3}{c}{Carbon cost (t CO$_2$/yr per MW)} \\", r"\cmidrule(lr){3-5}",
            r"Region & Gas price & AEF $\times$ hours & MEF $\times$ hours & MEF $\times$ hours $\times$ regimes \\", r"\midrule"]
    for i, r in enumerate(regions):
        o = res[r]
        for j, (per, lab) in enumerate((("all", "All hours"), ("cheap gas", "Cheap gas"), ("expensive gas", "Expensive gas"))):
            cells = [cell(o["est"][per][k]) for k in SHOWN]
            rows.append(f"{NAME.get(r, r) if j == 0 else ''} & {lab} & " + " & ".join(cells) + r" \\")
        if i < len(regions) - 1:
            rows.append(r"\addlinespace")
    return "\n".join(rows + [r"\bottomrule", r"\end{tabular}"]) + "\n"


MAIN = ["MISO", "PJM", "ERCO"]


def write_tables(res):
    """Main text: MISO, PJM, ERCOT. SI: all five regions (adds the contiguous U.S. and the CAISO benchmark)."""
    t = ROOT / "paper" / "tables"
    (t / "battery_gas_levels.tex").write_text(latex(res, MAIN))
    (t / "battery_gas_levels_all.tex").write_text(latex(res, REGIONS))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=199)
    ap.add_argument("--regions", default=",".join(REGIONS))
    ap.add_argument("--tex-only", action="store_true", help="rebuild the table from output/tables/battery_gas_levels.json")
    a = ap.parse_args()
    if a.tex_only:
        res = json.loads((ROOT / "output" / "tables" / "battery_gas_levels.json").read_text())
        write_tables(res)
        return
    res = {r: run_region(r, a.boot, np.random.default_rng(SEED + i)) for i, r in enumerate(a.regions.split(","))}
    tag = "" if a.boot >= 99 else "_test"
    (ROOT / "output" / "tables" / f"battery_gas_levels{tag}.json").write_text(json.dumps(res, indent=1))
    if not tag and set(res) == set(REGIONS):
        write_tables(res)


if __name__ == "__main__":
    main()
