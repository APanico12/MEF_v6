# MEF_v6: state-dependent marginal emission factors

Code and data for the paper by Panico, Burlinson and Grossi. The paper asks whether the state of the generation mix, the coal
share of the marginal megawatt-hour, adds information when a marginal emission factor (MEF) is computed. It audits
Markov-switching models of hourly U.S. emissions (2019--2025; PJM, MISO, ERCOT, CAISO and the contiguous U.S.) against metered
generation by fuel, and values the carbon cost of a battery under the average emission factor, an hour-of-day MEF and an
hour + regime MEF, in hours of cheap and of expensive gas.

## Layout
```
src/mef/    the package: data loading, emissions identity, Markov-switching ARX (msarx.py), regime tests (tests_regime.py),
            benchmarks, battery scheduling and application, plotting; placebo.py holds the wild-bootstrap simulation helpers
scripts/    the pipeline, numbered; each script's docstring says what it reads and writes
tests/      unit tests (python -m pytest tests) and reference files for the CHP test
data/       processed/ holds the cached hourly data; raw/RNGWHHDd.xls is the Henry Hub price file the code reads at run time
            (see data/README.md)
output/     models/ holds the fitted models the scripts load; tables/ holds the csv and json results and the generated .tex tables
config.yaml sample period, regions, model settings
```
The manuscript and the Online Supplement are not part of the repository (`paper/` is in `.gitignore`). The scripts write the
tables and figures they include into `paper/tables`, `paper/img` and `paper/SI_img`, so in a fresh clone create these folders
first: `mkdir -p paper/tables paper/img paper/SI_img`.

## Set-up
Python 3.10 or later. `pip install -e .` installs the package and its dependencies (pandas, numpy, scipy, statsmodels, arch,
patsy, scikit-learn, matplotlib, openpyxl, xlrd, pyarrow, pyyaml, joblib). If another `mef` package is installed (for instance
from an earlier version of this project), run the scripts with `PYTHONPATH=src` so that they import this one, and do not use
`python -I`, which ignores `PYTHONPATH`. R is optional: script 03 calls it for the nonlinearity tests (`rscript` in config.yaml).

All Markov-switching models are estimated with the package's own EM and quasi-Newton code (`src/mef/msarx.py`), with robust
standard errors; statsmodels is used only for OLS, ARIMA, unit-root and autocorrelation tools.

## Pipeline
Run from the folder that contains `config.yaml`. The fitted models are already in `output/models`, so the scripts that only read
fits run without re-estimating; the scripts that estimate (05, 07 and the robustness scripts) refit them. Tables and figures are
numbered as in the final manuscript; S denotes the Online Supplement.

| Script | What it does | Tables and figures |
|---|---|---|
| 01_build_data | reads the raw EIA-930 workbooks and the Henry Hub file, writes `data/processed` (not needed if the parquet files are present) | |
| 02_identity, 02b_identity_intercept | the emissions identity; 02b's `identity_intercept.tex` is printed as `paper/tables/identity_v6.tex` (copy it by hand) | S4 |
| 03_descriptives_and_unit_roots | summary statistics, unit roots with breaks, residual diagnostics | Table 1, Figures 2 and 3, S3 (S2 with 09) |
| 05_msarx_us48 | national models (`output/models/US48_*`), hour-of-day MEF | Figure 7 |
| 07_isos_and_tvtp | the four ISOs with constant and gas-price transitions (`output/models/<R>_msi*`) | Figure 5 |
| 06_benchmarks | yearly linear benchmarks and the national model comparison | Table 2, Figure 4 |
| 29_regional_benchmarks | the same model comparison for each ISO (uses 06's table builder) | S13 to S16 |
| 04_regime_tests | CHP and LMC-LRT tests for the number of regimes, Gaussian null and wild-bootstrap null (`--null wild`) | Table 3 Panel A, S17 |
| 04b_slope_given_variance | the slope test given switching variances | Table 3 Panel B |
| 11_physical_routes | coal shares from metered generation (`routes.json`), demand shocks, up and down hours | S22 to S25 |
| 05g_regional_table | the regional table (run after 11) | Table 4 |
| 22_wild_slope_gaps | the slope gaps a wild-bootstrap null without regimes reproduces (run after 05g) | S18 |
| 05c_robustness, 05e_intercept_restriction | three regimes, the MSIH comparison, CAISO by year; the intercept test | S19, S26, S27; S10 |
| 27_tvtp_table | likelihood-ratio test of gas-price transitions, durations | Table 5 |
| 18_price_blind | the price-blind regressions of the constant-transition regimes on the gas price | inputs of Table 6 |
| 19_exhibits | metered coal shares by route (from 11) and the fuel-price table (from 18) | Figure 6, Table 6 |
| 28_battery_gas_levels | the carbon cost of a battery under the three measures, by gas price | Table 7 |
| 09_supplement, 14_carbon_uncertainty, 26_spike_diagnostic | SI tables and the residual dashboards; posterior s.d. of the MEF; spike diagnostic | S1, S2, S5 to S9, S11, S12, S28 and the SI figures; S20; S21 |
| 10_sync_paper | copies the generated `.tex` tables from `output/tables` into `paper/tables` | |
| make_carbon_system_mechanism | the mechanism diagram | Figure 1 |

28 loads the battery helpers of `34_ladder`, which loads those of `17_hour_bands`; the tables these two scripts write are not in
the final paper.

04 keeps each finished test in `output/tables/regime_tests_cache.json` and 22 each region's draws in
`output/tables/wild_slope_gaps.json`; both skip what is saved on reruns, so delete an entry to run it again. `paper/tables`
holds the tables as printed in the paper.
