"""06_benchmarks - yearly linear benchmarks (matched regressors and seasonals) and Figure methods_comparison.

Left: annual expected MEF sum_k xi_t|T(k) beta_k from the full-sample TVTP MSI-ARX (main model) (95% band from the
robust covariance of beta), the two regime MEFs, the physical bounds, and the annual share of hours in
the High-MEF regime. Right: yearly benchmark MEFs (US-FE, Hawkes, ARIMA-FE, one-regime ARX) and the AEF.
Requires output/models/US48_msi_tvtp.joblib (main model) from 05_msarx_us48.py.
"""
import re

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mef.benchmarks import by_year, compare_models
from mef.data import ROOT, tvtp_driver, load_config, load_region
from mef.identity import bounds
from mef import pubplot as pp
from mef.plotting import save_figure

REG_COLORS = {0: pp.REGIME["Low"], 1: pp.REGIME["High"]}
K3_TVTP_ROW = True        # v5 Table 5 row "MSI-ARX K=3, TVTP"; set False if the k = 3 TVTP fit does not converge cleanly
DROP_FROM_TABLE = ("Threshold",)   # removed from the comparison tables on 2026-11-03 (authors' choice)
BENCH_STYLE = {                       # pubplot MODEL colours; markers and line styles carry identity too
    "ARX": (pp.MODEL["ARX"], "o", "-", "ARX (1 regime)"),
    "US-FE": (pp.MODEL["US-FE"], "s", "-", "US-FE"),
    "Hawkes": (pp.MODEL["Hawkes"], "^", "-", "Hawkes"),
    "ARIMA-FE": (pp.MODEL["ARIMA"], "D", "-", "ARIMA-FE"),
    "AEF": (pp.MODEL["Average"], "v", "--", "Average (AEF)"),
}


def annual_expected_mef(df, m):
    xi = m["smoothed"]
    years = df.loc[xi.index, "year"]
    rows = []
    for y, g in xi.groupby(years.to_numpy()):
        w = g.mean().to_numpy()
        mef = w @ m["mef"]
        se = np.sqrt(w @ m["mef_cov"] @ w)
        rows.append({"year": y, "mef": mef, "lo": mef - 1.96 * se, "hi": mef + 1.96 * se, "coal_share_hours": w[1]})
    return pd.DataFrame(rows)


def fig_methods_comparison(ann, bench, m, lo, hi):
    """(a) annual expected MEF and the two regime MEFs; (b) benchmark MEFs by year, each line labelled at its 2025 end;
    (c) share of High-MEF hours by year. No legend boxes."""
    fig = plt.figure(figsize=(pp.WIDTH["text"], pp.WIDTH["text"] * 0.44), layout="constrained")
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.12])
    ax = fig.add_subplot(gs[0, 0])
    axr = fig.add_subplot(gs[0, 1], sharey=ax)
    years = ann["year"]

    ax.set_ylim(min(0.3, bench["mef"].min() - 0.05), hi + 0.08)
    third = max(len(years) // 3, 1)
    wide = lambda sl: [*m["mef"], *ann["mef"].iloc[sl], lo, hi]
    pp.bound_labels(ax, [(lo, r"$\theta_{gas}$"), (hi, r"$\theta_{coal}$")], left_ys=wide(slice(0, third)),
                    right_ys=wide(slice(-third, None)))
    for k, name in [(0, "Low-MEF regime"), (1, "High-MEF regime")]:
        ax.axhline(m["mef"][k], color=REG_COLORS[k], lw=1.2, ls="-")
        ax.annotate(name, (0, m["mef"][k]), xycoords=("axes fraction", "data"), xytext=(3, 2 if k else -9),
                    textcoords="offset points", color=REG_COLORS[k], fontsize=7.5, fontweight="bold")
    ax.errorbar(years, ann["mef"], yerr=[ann["mef"] - ann["lo"], ann["hi"] - ann["mef"]], color=pp.OI["black"],
                marker="o", ms=3.5, lw=1.1, capsize=2)
    ax.set_ylabel("Fossil MEF (t CO$_2$/MWh)")
    ax.set_xticks(years)
    ax.tick_params(axis="x", which="minor", bottom=False)
    ax.set_xlabel("Year")

    axs = ax.inset_axes([0.13, 0.52, 0.84, 0.30])           # (c) share of High-MEF hours, inside panel (a)
    axs.bar(years, 100 * ann["coal_share_hours"], color=REG_COLORS[1], width=0.6, lw=0)
    axs.set_title("High-MEF hours (%)", fontsize=7.5, loc="left", pad=2)
    axs.set_ylim(0, 100)
    axs.set_yticks([0, 50, 100])
    axs.set_xticks(years)
    axs.tick_params(labelbottom=False, labelsize=7.5)
    axs.tick_params(axis="x", which="minor", bottom=False)
    axs.patch.set_alpha(0)
    axs.spines["left"].set_color(pp.GREY["dark"])
    axs.spines["bottom"].set_color(pp.GREY["dark"])

    from matplotlib.lines import Line2D

    handles = []
    for meth, (col, mk, ls, label) in BENCH_STYLE.items():
        b = bench[bench["method"] == meth].sort_values("year")
        axr.errorbar(b["year"], b["mef"], yerr=1.96 * b["se"].fillna(0), color=col, marker=mk, ms=3.5, ls=ls, lw=1.1,
                     capsize=2)
        handles.append(Line2D([], [], color=col, marker=mk, ms=3.5, ls=ls, lw=1.1, label=label))
    piv = bench.pivot(index="year", columns="method", values="mef")
    pp.bound_labels(axr, [(lo, r"$\theta_{gas}$"), (hi, r"$\theta_{coal}$")],
                    left_ys=[*piv.iloc[:third].to_numpy().ravel(), lo, hi],
                    right_ys=[*piv.iloc[-third:].to_numpy().ravel(), lo, hi])
    axr.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.88), ncol=2, frameon=False, fontsize=8, handlelength=2.2, columnspacing=1.6)
    axr.set_xlim(years.iloc[0] - 0.4, years.iloc[-1] + 0.4)
    axr.set_xticks(years)
    axr.tick_params(axis="x", which="minor", bottom=False)
    axr.tick_params(labelleft=True)
    axr.set_xlabel("Year")
    pp.panel_labels(np.array([ax, axr]), x=-0.1)
    return fig


def main(figures_only=False):
    cfg = load_config()
    pp.set_style()
    df = load_region("US48", cfg)
    lo, hi = bounds(df)
    m = joblib.load(ROOT / "output" / "models" / "US48_msi_tvtp.joblib")      # main model

    tables = ROOT / cfg["paths"]["output"] / "tables"
    ann = annual_expected_mef(df, m)
    ann.to_csv(tables / "us48_annual_expected_mef.csv", index=False)
    print(ann.round(4).to_string(index=False))
    if figures_only:
        bench = pd.read_csv(tables / "us48_benchmarks_by_year.csv")
    else:
        bench = by_year(df)
        bench.to_csv(tables / "us48_benchmarks_by_year.csv", index=False)
        print(bench.pivot(index="year", columns="method", values="mef").round(4).to_string())

        names = ["msi", "msi_tvtp", "msih", "msi_k3", "msih_k3"]                # msih_k3 from 05c_robustness
        if K3_TVTP_ROW:                                                        # dropped if it does not converge cleanly
            names.append("msi_k3_tvtp")
        saved = {n: joblib.load(ROOT / "output" / "models" / f"US48_{n}.joblib") for n in names}
        comp = compare_models(df, z=tvtp_driver(df, cfg), saved=saved)
        comp.to_csv(tables / "us48_benchmark_table.csv", index=False)
        print(comp.to_string(index=False))
    if (tables / "us48_benchmark_table.csv").exists():
        comp = pd.read_csv(tables / "us48_benchmark_table.csv")
        (tables / "us48_benchmark_table.tex").write_text(benchmark_latex(comp, lo, hi))

    fig = fig_methods_comparison(ann, bench, m, lo, hi)
    save_figure(fig, "methods_comparison")
    plt.close(fig)


def benchmark_latex(t, lo, hi):
    """Table 4: fit, MEFs with the implied marginal coal shares s_k, expected durations, 2025 RMSE."""
    lines = [r"\begin{tabular}{llrrrlllr}", r"\toprule",
             r"Model & $K$ & log-lik. & Params & BIC & MEF (t/MWh) & $s_k$ & Duration (h) & RMSE 2025 \\",
             r"\midrule"]
    blank = lambda v: v is None or (isinstance(v, float) and np.isnan(v)) or v == ""
    t = t[~t["model"].str.startswith(DROP_FROM_TABLE)]       # still estimated (csv), not shown in the paper
    for _, r in t.iterrows():
        llf = "--" if pd.isna(r["llf"]) else f"{r['llf']:,.0f}"
        npar = "--" if pd.isna(r["n_params"]) else f"{int(r['n_params'])}"
        bic = "--" if pd.isna(r["bic"]) else f"{r['bic']:,.0f}"
        mefs = [float(x) for x in str(r["mef"]).split(" / ")]
        mef = " / ".join(f"{x:.3f}" for x in mefs)
        sk = r.get("s_k")
        sk = " / ".join(f"{(x - lo) / (hi - lo):.2f}" for x in mefs) if blank(sk) else sk
        dur = "--" if blank(r.get("duration")) else r["duration"]
        k = r.get("k")
        if blank(k):
            k = "2$^a$" if r["model"].startswith("Threshold") else "--" if r["model"].startswith("Gradient") else "1"
        else:
            k = f"{int(k)}"
        name = re.sub(r"\$K=(\d),", r"$K=\1$,", r["model"].replace(" k=", " $K="))  # display K; the keys keep "k="
        name = name + "$" if name.count("$") % 2 else name
        lines.append(f"{name} & {k} & {llf} & {npar} & {bic} & {mef} & {sk} & {dur} & {r['rmse_2025']:.3f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    import sys
    main(figures_only="--figures-only" in sys.argv)
