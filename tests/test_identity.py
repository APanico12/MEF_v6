import pytest

from mef.data import ROOT, load_config, load_region
from mef.identity import bounds, coal_share, identity_table

CFG = load_config()
REGIONS = list(CFG["regions"])
PROCESSED = ROOT / CFG["paths"]["processed"]


def _region(region):
    if not (PROCESSED / f"{region}.parquet").exists():
        pytest.skip("processed data missing: run scripts/01_build_data.py")
    return load_region(region, CFG)


@pytest.mark.parametrize("region", REGIONS)
def test_emissions_identity_r2(region):
    """E_t regressed on coal, gas and oil generation: R^2 >= 0.9999 in every year for US48 (minimum
    0.999947, in 2021); >= 0.999 for the ISOs, where the unregressed 'other' emissions reach 2% of E."""
    t = identity_table(_region(region), region)
    yearly = t[t["year"] != "all"]
    floor = 0.9999 if region == "US48" else 0.999
    assert (yearly["r2"] >= floor).all(), yearly[["year", "r2"]]


@pytest.mark.parametrize("region", REGIONS)
def test_clean_data(region):
    df = _region(region)
    assert not df.isna().any().any()
    assert (df.index.to_series().diff().dropna() == "1h").all()
    assert (df["emissions"] > 0).all() and (df["gen_cg"] > 0).all()
    assert df["imputed"].mean() < 0.01
    resid = df["emissions"] - df[["em_coal", "em_gas", "em_oil", "em_other"]].sum(axis=1)
    assert resid.abs().max() < 1e-6


@pytest.mark.parametrize("region", REGIONS)
def test_bounds(region):
    lo, hi = bounds(_region(region))
    assert 0.38 < lo < 0.46 and 0.95 < hi < 1.11
    assert coal_share(lo, lo, hi) == pytest.approx(0) and coal_share(hi, lo, hi) == pytest.approx(1)
