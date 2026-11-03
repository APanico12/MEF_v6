"""02_identity - emissions identity by region and year: theta table, R^2, MEF bounds (finding F1).

Writes output/tables/identity.csv (EIA and OLS factors, R^2 by region and year; the main text's R^2 bound).
"""
import pandas as pd

from mef.data import ROOT, load_config, load_region
from mef.identity import identity_table


def main():
    cfg = load_config()
    t = pd.concat([identity_table(load_region(r, cfg), r) for r in cfg["regions"]], ignore_index=True)
    out = ROOT / cfg["paths"]["output"] / "tables"
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "identity.csv", index=False)

    yearly = t[t["year"] != "all"]
    print(yearly.groupby("region", sort=False).agg(
        r2_min=("r2", "min"), theta_coal_min=("theta_coal_eia", "min"), theta_coal_max=("theta_coal_eia", "max"),
        theta_gas_min=("theta_gas_eia", "min"), theta_gas_max=("theta_gas_eia", "max"),
        within_year_sd_coal=("theta_coal_eia_sd", "max"), within_year_sd_gas=("theta_gas_eia_sd", "max"),
    ).round(5).to_string())
    print(f"\nWrote {out / 'identity.csv'}")


if __name__ == "__main__":
    main()
