"""02b_identity_intercept - the emissions identity with and without an intercept, by region and year.

Companion of 02_identity.py for the Online Supplement. `fit_identity` regresses hourly emissions on coal, gas and oil
generation without an intercept; EIA's small "other" category is left out. Here the same regression is run with an
intercept, to see whether the estimates move towards EIA's published factors, and the share of "other" emissions is
reported. In CAISO coal supplies about 0.1% of fossil generation and its coefficient is not identified.
Writes output/tables/identity_intercept.csv and the SI table identity_intercept.tex (published factors, OLS with an intercept, R^2;
CAISO's coal coefficient is left blank).
"""
import numpy as np
import pandas as pd

from mef.data import ROOT, load_config, load_region
from mef.identity import FUELS


REGION_NAME = {"US48": "Contiguous U.S.", "ERCO": "ERCOT", "CISO": "CAISO"}   # labels in the table


def fit(d, const):
    cols = [f"gen_{f}" for f in FUELS if d[f"gen_{f}"].abs().sum() > 0]
    A = d[cols].to_numpy().astype(float)
    if const:
        A = np.column_stack([A, np.ones(len(A))])
    b = np.linalg.lstsq(A, d["emissions"].to_numpy(), rcond=None)[0]
    return dict(zip(cols, b))


def write_table(cfg):
    """SI table: EIA factors, OLS factors with an intercept and R^2 (centred), by region and year."""
    lines = [r"\begin{tabular}{llrrrrr}", r"\toprule",
             r"Region & Year & $\theta_{coal}^{EIA}$ & $\theta_{gas}^{EIA}$ & $\hat\theta_{coal}$ & $\hat\theta_{gas}$ & $R^2$ \\",
             r"\midrule"]
    for region in cfg["regions"]:
        df = load_region(region, cfg)
        for key, d in list(df.groupby("year")) + [("all", df)]:
            cols = [c for c in (f"gen_{f}" for f in FUELS) if d[c].abs().sum() > 0]
            if region == "CISO":                                    # coal is too small to identify: not a regressor
                cols = [c for c in cols if c != "gen_coal"]
            A = np.column_stack([d[cols].to_numpy().astype(float), np.ones(len(d))])
            y = d["emissions"].to_numpy()
            b = dict(zip(cols, np.linalg.lstsq(A, y, rcond=None)[0]))
            r = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
            r2 = 1 - r @ r / ((y - y.mean()) @ (y - y.mean()))
            coal = "--" if region == "CISO" else f"{b['gen_coal']:.3f}"
            lines.append(f"{REGION_NAME.get(region, region)} & {key} & {d['theta_coal'].mean():.3f} & {d['theta_gas'].mean():.3f} & {coal} & "
                         f"{b['gen_gas']:.3f} & {r2:.5f} \\\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    out = ROOT / cfg["paths"]["output"] / "tables"
    (out / "identity_intercept.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    cfg = load_config()
    rows = []
    for region in cfg["regions"]:
        df = load_region(region, cfg)
        for key, d in list(df.groupby("year")) + [("all", df)]:
            a, b = fit(d, False), fit(d, True)
            for f in ("coal", "gas"):
                k = f"gen_{f}"
                if k in a:
                    eia = d[f"theta_{f}"].mean()
                    rows.append({"region": region, "year": key, "fuel": f, "theta_eia": eia, "ols_no_intercept": a[k],
                                 "ols_intercept": b[k], "abs_dev_no_intercept": abs(a[k] - eia),
                                 "abs_dev_intercept": abs(b[k] - eia),
                                 "other_share": d["em_other"].sum() / d["emissions"].sum()})
    t = pd.DataFrame(rows)
    write_table(cfg)
    out = ROOT / cfg["paths"]["output"] / "tables"
    t.to_csv(out / "identity_intercept.csv", index=False)

    y = t[t["year"] != "all"]
    oth = y[y["region"] != "CISO"]
    for f in ("coal", "gas"):
        u = oth[oth["fuel"] == f]
        print(f"{f}, regions other than CAISO: mean |estimate - EIA| {u['abs_dev_no_intercept'].mean():.4f} without an intercept, "
              f"{u['abs_dev_intercept'].mean():.4f} with one; closer with the intercept in "
              f"{int((u['abs_dev_intercept'] < u['abs_dev_no_intercept']).sum())} of {len(u)} region-years")
    c = y[(y["region"] == "CISO") & (y["fuel"] == "coal")]
    print("CAISO coal coefficient, no intercept: min %.2f max %.2f; with intercept: min %.2f max %.2f" % (
        c["ols_no_intercept"].min(), c["ols_no_intercept"].max(), c["ols_intercept"].min(), c["ols_intercept"].max()))
    # CAISO: what dropping coal from the regression costs (share of emissions that coal accounts for at EIA's factor; fit lost)
    dc = load_region("CISO", cfg)
    cr = []
    for key, d in list(dc.groupby("year")) + [("all", dc)]:
        e = d["emissions"].to_numpy()
        r2 = []
        for cols in (["gen_coal", "gen_gas", "gen_oil"], ["gen_gas", "gen_oil"]):
            A = np.column_stack([d[cols].to_numpy().astype(float), np.ones(len(d))])
            res = e - A @ np.linalg.lstsq(A, e, rcond=None)[0]
            r2.append(1 - res @ res / ((e - e.mean()) @ (e - e.mean())))
        cr.append({"year": key, "coal_emissions_share": (d["theta_coal"] * d["gen_coal"]).sum() / e.sum(),
                   "r2_with_coal": r2[0], "r2_without_coal": r2[1], "r2_loss": r2[0] - r2[1]})
    cr = pd.DataFrame(cr)
    cr.to_csv(out / "identity_caiso_coal.csv", index=False)
    yy = cr[cr["year"] != "all"]
    print("CAISO: coal at EIA's factor is at most %.2f%% of emissions in any year; dropping it lowers R2 by at most %.5f" % (
        100 * yy["coal_emissions_share"].max(), yy["r2_loss"].max()))
    sh = y.drop_duplicates(["region", "year"]).groupby("region")["other_share"].agg(["min", "max"]).round(4)
    print("share of 'other' emissions in total emissions (min, max over years):\n", sh.to_string())
    print(f"\nWrote {out / 'identity_intercept.csv'}")


if __name__ == "__main__":
    main()
