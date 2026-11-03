"""Load EIA hourly data for US48 and ISOs, enforce units, build net load, cache to parquet.

Units after loading: generation and demand in MWh/h, emissions in metric t CO2/h, emission
factors theta_f in t CO2/MWh. EIA publishes the factors in lbs/kWh and computes
E_f = factor_f * max(G_f, 0) * 1000 / 2204.62 (checked to machine precision for every region).

ISO hours with missing published emissions are rebuilt from that identity using EIA's adjusted
generation and the nearest available factor; hours with no generation either are interpolated.
Both are flagged in `imputed`.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
LBS_KWH_PER_T_MWH = 2.20462

# EIA fuel codes -> our names. Codes not listed are summed into gen_other.
FUELS = {"COL": "coal", "NG": "gas", "OIL": "oil", "NUC": "nuclear", "WAT": "hydro",
         "WND": "wind", "SUN": "solar", "GEO": "geothermal"}
ALL_CODES = ["COL", "NG", "NUC", "OIL", "GEO", "WAT", "PS", "SUN", "SNB", "WND", "WNB",
             "BAT", "OES", "UES", "OTH", "UNK"]
FOSSIL = ["COL", "NG", "OIL"]


def load_config(path=None):
    with open(path or ROOT / "config.yaml") as f:
        return yaml.safe_load(f)


def read_raw(region, cfg=None):
    """Read the 'Published Hourly Data' sheet of one region's EIA workbook."""
    cfg = cfg or load_config()
    df = pd.read_excel(ROOT / cfg["regions"][region], sheet_name="Published Hourly Data")
    df.columns = df.columns.str.strip()
    return df


def _gen(raw, code):
    """Generation by fuel: EIA's adjusted series for BAs (raw series where it is missing), the
    plain series for US48."""
    g = pd.Series(np.nan, index=raw.index)
    for col in (f"Adjusted {code} Gen", f"NG: {code}"):
        if col in raw:
            g = g.fillna(raw[col].astype(float))
    return g


def standardize(raw, region, start, end):
    """Map one raw EIA sheet to the v2 column set, restricted to local dates [start, end]."""
    raw = raw.copy()
    raw["utc"] = pd.to_datetime(raw["UTC time"])
    raw["local_time"] = pd.to_datetime(raw["Local time"])
    raw["local_date"] = pd.to_datetime(raw["Local date"])
    raw = raw[(raw["local_date"] >= start) & (raw["local_date"] <= end)]
    raw = raw.sort_values("utc").reset_index(drop=True)

    full = pd.date_range(raw["utc"].iloc[0], raw["utc"].iloc[-1], freq="h")
    if len(full) != len(raw) or raw["utc"].duplicated().any():
        raise ValueError(f"{region}: UTC index is not a complete hourly grid")

    out = pd.DataFrame({"utc": raw["utc"], "local_time": raw["local_time"],
                        "local_date": raw["local_date"]})
    # Clock hour 0..23 (hour beginning). EIA's "Hour" counts hours within the local date and
    # runs 1..23 / 1..25 on DST days, so it is not a clock hour.
    out["hour"] = (out["local_time"] - pd.Timedelta("1h")).dt.hour
    out["year"] = out["local_date"].dt.year
    out["month"] = out["local_date"].dt.month
    out["dow"] = out["local_date"].dt.dayofweek

    out["demand"] = raw["Adjusted demand"] if "Adjusted demand" in raw else raw["Demand"]
    out["net_gen"] = (raw["Adjusted net generation"] if "Adjusted net generation" in raw
                      else raw["Net generation"])

    gens = {code: _gen(raw, code) for code in ALL_CODES}
    for code, name in FUELS.items():
        g = gens[code].fillna(0.0)
        out[f"gen_{name}"] = g.clip(lower=0) if code in FOSSIL else g
    out["gen_other"] = sum(gens[c].fillna(0.0) for c in ALL_CODES if c not in FUELS)
    out["gen_cg"] = out["gen_coal"] + out["gen_gas"]
    out["gen_fossil"] = out["gen_cg"] + out["gen_oil"]
    out["gen_ren"] = out[["gen_wind", "gen_solar", "gen_hydro", "gen_geothermal"]].sum(axis=1)
    out["net_load"] = out["demand"] - out["gen_wind"] - out["gen_solar"]

    # Emission factors (lbs/kWh -> t/MWh) and fuel emissions (t/h).
    for code, name in [("COL", "coal"), ("NG", "gas"), ("OIL", "oil")]:
        out[f"theta_{name}"] = raw[f"CO2 Factor: {code}"].astype(float) / LBS_KWH_PER_T_MWH
        out[f"em_{name}"] = raw[f"CO2 Emissions: {code}"].astype(float)
    out["em_other"] = raw["CO2 Emissions: Other"].astype(float)
    out["emissions"] = raw["CO2 Emissions Generated"].astype(float)

    # Where E is published, a blank fuel component is zero (EIA's total skips it; e.g. MISO
    # reports oil in 24 hours only, ERCO never). Blanks remain only in hours without E.
    published = out["emissions"].notna()
    for c in ["em_coal", "em_gas", "em_oil", "em_other"]:
        out.loc[published, c] = out.loc[published, c].fillna(0.0)

    out = _clean(out, gens)
    return _supply_side_load(out, raw).set_index("utc")


def _supply_side_load(out, raw):
    """Total interchange and the supply-side load (v4): load = net generation + net imports = net_gen - interchange.

    EIA-930's reported demand does not satisfy demand = net generation - total interchange hour by hour in every BA
    (in PJM the hourly gap has a standard deviation of about 2.5 GW), so v4 measures load from the supply side. The
    columns above are left unchanged; interchange gets its own spike cleaning (positive = net exports)."""
    col = "Adjusted total interchange" if "Adjusted total interchange" in raw else "Total interchange"
    ti = pd.Series(pd.to_numeric(raw[col], errors="coerce").to_numpy(), index=out.index)
    ti[_spikes(ti.ffill().bfill())] = np.nan
    out["interchange"] = ti.interpolate(limit_direction="both")
    out["load_supply"] = out["net_gen"] - out["interchange"]
    out["net_load_supply"] = out["load_supply"] - out["gen_wind"] - out["gen_solar"]
    # Fuel-sum load: the sum of fuel-type generation minus total interchange. It drops EIA's
    # net-generation discrepancy and is the load measure consistent with how EIA builds emissions.
    out["load_fuelsum"] = out[[f"gen_{f}" for f in ("coal", "gas", "oil", "nuclear", "hydro", "wind", "solar", "geothermal", "other")]].sum(axis=1) - out["interchange"]
    out["net_load_fuelsum"] = out["load_fuelsum"] - out["gen_wind"] - out["gen_solar"]
    return out


def _spikes(s, z_max=10.0):
    """Gross single-hour errors: |robust z| against a 25-hour rolling median above z_max."""
    med = s.rolling(25, center=True, min_periods=1).median()
    mad = (s - med).abs().rolling(24 * 7, center=True, min_periods=1).median()
    return ((s - med).abs() / (1.4826 * mad)) > z_max


def _clean(out, gens):
    """Repair EIA reporting gaps and errors; every touched hour is flagged in `imputed`.

    (a) Emissions missing, generation present: rebuild E_f = theta_f * G_f with the nearest factor.
    (b) Coal or gas generation missing from both EIA series (EIA then publishes E without that
        fuel), or a gross spike in emissions/generation: interpolate generation and emissions.
    (c) Gross spike in demand only: interpolate demand and net load.
    """
    rebuild = out["emissions"].isna() & gens["COL"].notna().values & gens["NG"].notna().values
    for name in ["coal", "gas", "oil"]:
        th = out[f"theta_{name}"].ffill().bfill()
        out[f"theta_{name}"] = out[f"theta_{name}"].fillna(th)
        out[f"em_{name}"] = out[f"em_{name}"].fillna((th * out[f"gen_{name}"]).fillna(0.0).where(rebuild))
    out["em_other"] = out["em_other"].interpolate(limit_direction="both")
    out.loc[rebuild, "emissions"] = out.loc[rebuild, ["em_coal", "em_gas", "em_oil", "em_other"]].sum(axis=1)

    supply = [c for c in out if c.startswith(("gen_", "em_"))] + ["emissions", "net_gen"]
    bad_supply = (gens["COL"].isna().values | gens["NG"].isna().values
                  | _spikes(out["emissions"]) | _spikes(out["gen_cg"]))
    bad_demand = bad_supply | _spikes(out["demand"])
    out.loc[bad_supply, supply] = np.nan
    out.loc[bad_demand, ["demand", "net_load"]] = np.nan
    out[supply + ["demand", "net_load"]] = out[supply + ["demand", "net_load"]].interpolate(limit_direction="both")

    out["imputed"] = rebuild | bad_supply | bad_demand
    return out


def build_region(region, cfg=None, cache=True):
    cfg = cfg or load_config()
    df = standardize(read_raw(region, cfg), region, cfg["sample"]["start"], cfg["sample"]["end"])
    if cache:
        dest = ROOT / cfg["paths"]["processed"]
        dest.mkdir(parents=True, exist_ok=True)
        df.to_parquet(dest / f"{region}.parquet")
    return df


def load_region(region, cfg=None):
    """Load a processed region from the parquet cache (run scripts/01_build_data.py first)."""
    cfg = cfg or load_config()
    path = ROOT / cfg["paths"]["processed"] / f"{region}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run scripts/01_build_data.py")
    return pd.read_parquet(path)


def load_henry_hub(cfg=None):
    """Daily Henry Hub spot price ($/MMBtu) from EIA RNGWHHDd.xls, restricted to the sample."""
    cfg = cfg or load_config()
    raw = pd.read_excel(ROOT / cfg["prices"]["henry_hub_daily"], sheet_name="Data 1")
    raw.columns = ["date", "price"]
    raw = raw.dropna()
    s = pd.Series(raw["price"].astype(float).values, index=pd.to_datetime(raw["date"]), name="henry_hub")
    return s.loc[cfg["sample"]["start"]:cfg["sample"]["end"]]


def tvtp_driver(df, cfg=None):
    """TVTP driver z_{t-1} for each hour of df: ln Henry Hub on the last trading day before the local date ($/MMBtu,
    in logs), known before the hour. The Henry Hub file starts on 2019-01-02, so the first two sample days take its
    first price."""
    cfg = cfg or load_config()
    hh = load_henry_hub_full(cfg)
    days = pd.DatetimeIndex(df["local_date"].unique()).sort_values()
    gas = hh.reindex(hh.index.union(days)).ffill().shift(1).bfill().reindex(days)
    return df["local_date"].map(pd.Series(np.log(gas.values), index=days)).to_numpy()


def load_henry_hub_full(cfg=None):
    """Daily Henry Hub spot price over the whole file (no sample restriction)."""
    cfg = cfg or load_config()
    raw = pd.read_excel(ROOT / cfg["prices"]["henry_hub_daily"], sheet_name="Data 1").dropna()
    raw.columns = ["date", "price"]
    return pd.Series(raw["price"].astype(float).values, index=pd.to_datetime(raw["date"]), name="henry_hub")


def daily(df):
    """Daily means of the hourly series (t/h and MWh/h), indexed by local date."""
    cols = ["emissions", "gen_cg", "gen_coal", "gen_gas", "gen_oil", "gen_ren", "net_load", "demand", "net_gen"]
    d = df.groupby("local_date")[cols].mean()
    d["year"], d["month"], d["dow"] = d.index.year, d.index.month, d.index.dayofweek
    return d
