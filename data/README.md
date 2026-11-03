# Data

`processed/` holds the cached hourly data the analysis loads, one parquet file per region (CISO, ERCO, MISO, PJM, US48) plus
`henry_hub.parquet`. They are built from EIA's hourly balancing-authority data (Form EIA-930: generation by fuel, CO2 emissions, net
generation, interchange and demand), 1 January 2019 to 31 December 2025, and from the daily Henry Hub natural gas spot price
(EIA series RNGWHHDd).

`raw/RNGWHHDd.xls` (Henry Hub daily spot prices, 0.3 MB) is included because the models and scripts read the full daily series from it at run time.
The other raw files are not included. To rebuild the parquet files with `scripts/01_build_data.py`, place the downloads at the paths in
`config.yaml`:

| Path | Content |
|---|---|
| data/raw/ISO/PJM.xlsx, MISO.xlsx, ERCO.xlsx, CISO.xlsx | EIA-930 workbooks of the four balancing authorities |
| data/raw/Region_US48.xlsx | EIA-930 workbook of the contiguous U.S. (Lower 48) |
| data/raw/RNGWHHDd.xls | Henry Hub daily spot prices (included) |

`config.yaml` also lists `data/raw/coal/MER_T09_09.csv` (coal receipts). It is read only if `tvtp_driver` is set to `ratio`, which the paper does not use.
