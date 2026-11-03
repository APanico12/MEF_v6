"""19_exhibits - composite exhibits of the v4 main text, built from the saved outputs of scripts 11-18.

Ex. 4  Figure: marginal coal share by route (dot-and-whisker), paper/img/Routes.pdf        (from routes.json)
Ex. 7  Panel A of the price exhibit, tables/price_panel.tex                                (price_robustness.json, henry_hub_tests.json)
Run: python scripts/19_exhibits.py
"""
import json

from mef import pubplot as pp
from mef.data import ROOT

T = ROOT / "output" / "tables"
REG = ["MISO", "PJM", "ERCO", "US48", "CISO"]
NAME = {"US48": "Contiguous U.S.", "PJM": "PJM", "MISO": "MISO", "ERCO": "ERCOT", "CISO": "CAISO (benchmark)"}


def f3(v):
    return ("$-$" if round(v, 3) < 0 else "") + f"{abs(v):.3f}"


def n0(v, sign=True):
    t = f"{abs(v):,.0f}"
    return ("$-$" + t) if round(v) < 0 else (("+" if sign else "") + t)


def fig_routes():
    d = json.load(open(T / "routes.json"))["supply"]
    routes = [("s_ols", "OLS route", "o"), ("s_ivD", "Load route", "s"), ("s_ivVRE", "Wind-and-solar route", "^"),
              ("s_ivNL", "Net-load route", "D")]
    pp.set_style()
    fig, axes = pp.figure("double", 0.42, ncols=2, sharey=True)
    cols = [pp.HOLLAND["marginal"], pp.HOLLAND["average"], pp.HOLLAND["damages"], pp.HOLLAND["gas"]]
    for ax, (j, lab) in zip(axes, [(0, "low"), (1, "high")]):
        for i, r in enumerate(REG):
            y = len(REG) - 1 - i
            for k, (q, nm, mk) in enumerate(routes):
                p, s = d[r]["fe"]["point"][lab][q], d[r]["fe"]["se"][lab][q]
                ax.errorbar(p, y + (k - 1.5) * 0.14, xerr=1.96 * s, fmt=mk, color=cols[k], ms=3.2, lw=0.8, capsize=0,
                            label=nm if i == 0 and j == 0 else None)
            ax.plot(d[r]["s_msarx"][j], y, marker="|", color="black", ms=11, mew=1.6, ls="none", label="Regime MEF ($s_k$)" if i == 0 and j == 0 else None)
        ax.set_title("Low-MEF regime" if j == 0 else "High-MEF regime")
        ax.set_xlabel("Coal share of the marginal fossil MWh")
        ax.set_xlim(-0.05, 0.65)
        ax.set_yticks(range(len(REG)))
        ax.set_yticklabels([NAME[r] for r in REG][::-1])
        ax.axvline(0, color=pp.GREY["light"], lw=0.6, zorder=0)
    axes[0].legend(loc="lower right", fontsize=6.5, ncols=1)
    pp.panel_labels(axes)
    pp.save(fig, "Routes", outdir=str(ROOT / "paper" / "img"), formats=("pdf",))


def tex_price_panel():
    pr = json.load(open(T / "price_robustness.json"))
    hh = json.load(open(T / "henry_hub_tests.json"))["within"]
    rows = [r"\begin{tabular}{lrrrr}", r"\toprule",
            r" & \multicolumn{4}{c}{Gas price $z=\ln$ Henry Hub (previous trading day)} \\", r"\cmidrule(lr){2-5}",
            r" & All controls & $+1$ s.d.\ (pp) & Within a calendar month & Non-winter days \\", r"\midrule"]
    for r in REG:
        z = pr[r]["reduced_form"]
        h = hh[r]
        sd = ("$-$" if z["effect_1sd_pp"] < 0 else "") + f"{abs(z['effect_1sd_pp']):.1f}"
        rows.append(f"{NAME[r]} & {f3(z['z_all'][0])} ({z['z_all'][1]:.3f}) & {sd} & {f3(h['within'][0])} ({h['within'][1]:.3f}) & "
                    f"{f3(h['nonwinter'][0])} ({h['nonwinter'][1]:.3f}) \\\\")
    return "\n".join(rows + [r"\bottomrule", r"\end{tabular}"]) + "\n"


def main():
    fig_routes()
    (T / "price_panel.tex").write_text(tex_price_panel())
    print("wrote Routes.pdf, price_panel.tex")


if __name__ == "__main__":
    main()
