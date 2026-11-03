"""01_build_data - read the EIA workbooks, clean them and cache one parquet per region (+ Henry Hub)."""
from joblib import Parallel, delayed

from mef.data import ROOT, build_region, load_config, load_henry_hub


def main():
    cfg = load_config()
    regions = list(cfg["regions"])
    frames = Parallel(n_jobs=len(regions))(delayed(build_region)(r, cfg) for r in regions)
    for region, df in zip(regions, frames):
        print(f"{region}: {len(df)} hours, {df.index[0]} to {df.index[-1]} UTC, "
              f"imputed {int(df['imputed'].sum())} ({df['imputed'].mean():.2%})")

    hh = load_henry_hub(cfg)
    hh.to_frame().to_parquet(ROOT / cfg["paths"]["processed"] / "henry_hub.parquet")
    print(f"Henry Hub: {len(hh)} trading days, {hh.index[0].date()} to {hh.index[-1].date()}")


if __name__ == "__main__":
    main()
