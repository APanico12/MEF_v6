"""Generate Figure: Carbon system mechanism (Merit-order dispatch and AEF vs MEF).

Square-shaped subplots representing the paper's interpretation of MEF:
  - Low-emission state (Gas at margin, MEF < AEF)
  - High-emission state (Coal at margin, MEF > AEF)

Adheres to Allan Chain, Jonathan P. Kastellec, and Holland et al. (PNAS 2022) publication standards.

Outputs:
  - paper/img/carbon_system_mechanism.pdf
  - paper/img/carbon_system_mechanism.png
"""
from pathlib import Path
import matplotlib.pyplot as plt

from mef import pubplot as pp

import matplotlib.patheffects as pe

def build_figure():
    pp.set_style("holland")
    
    # Match Fig 2 (hourly_gen.pdf) exact rendered font scale:
    # Fig 2 has MediaBox width 451.56 pt at \includegraphics[width=1\linewidth].
    # Fig 1 is included at \includegraphics[width=0.9\linewidth] (target width = 0.9 * 451.56 = 406.4 pt).
    # Setting w = 5.765 in yields a saved PDF MediaBox width of ~406.4 pt (exact 1:1 font scale with Fig 2).
    w = 5.765
    fig, axes = plt.subplots(nrows=2, ncols=2, figsize=(w, w), layout="constrained")
    
    # Axes mapping:
    # Column 0: Low-emission state (Gas at margin)
    # Column 1: High-emission state (Coal at margin)
    ax_low_disp, ax_high_disp = axes[0, 0], axes[0, 1]
    ax_low_emis, ax_high_emis = axes[1, 0], axes[1, 1]
    
    # Enforce square aspect ratio on all 4 plots
    for ax in axes.flat:
        ax.set_box_aspect(1)
    
    # EXACT COLORS (Swapped as requested: Blue for Gas, Red for Coal):
    # Coal: pp.REGIME["High"] (#A4343C, Solid Crimson Red)
    # Gas:  pp.REGIME["Low"]  (#044474, Solid Navy Blue)
    # VRE (cheap gas from Fig 9): pp.GAS_GROUP["cheap"] (#5C8C84, Solid Slate Teal / Sage)
    # AEF: Black dotted line
    col_gas = pp.REGIME["Low"]         # #044474 (Solid Navy Blue for Gas)
    col_coal = pp.REGIME["High"]       # #A4343C (Solid Crimson Red for Coal)
    col_vre = pp.GAS_GROUP["cheap"]    # #5C8C84 (Fig 9 Cheap gas: Solid Slate Teal / Sage)
    
    L = 1.5       # Total load
    dL = 0.15     # Incremental load pulse delta L
    
    # =========================================================================
    # ROW 1: ECONOMIC DISPATCH & MERIT ORDER
    # =========================================================================
    
    # --- Panel (a): Low-Emission State (Gas at margin) ---
    # Merit order: Coal baseload (c=26, cap=1.0) -> Gas peaker (c=44, cap=1.0)
    ax_low_disp.step([0, 1.0, 1.0, 2.0, 2.2], [26, 26, 44, 44, 44], where="post", color="black", lw=1.2, zorder=3)
    
    # Solid exact colors (alpha=1.0)
    ax_low_disp.axvspan(0, 1.0, ymin=0, ymax=26/55, facecolor=col_coal, zorder=2)
    ax_low_disp.axvspan(1.0, 1.5, ymin=0, ymax=44/55, facecolor=col_gas, zorder=2)
    ax_low_disp.axvspan(1.5, 2.0, ymin=0, ymax=44/55, facecolor="#FAFAFA", edgecolor=col_gas, ls="--", lw=0.9, zorder=2)
    
    # Demand line L = 1.5
    ax_low_disp.axvline(L, color="black", ls="--", lw=1.1, zorder=4)
    ax_low_disp.text(L - 0.05, 50, "Demand $L$", ha="right", va="center", fontsize=8.0, color="black")
    
    # Marginal pulse delta L (met by Gas)
    ax_low_disp.axvspan(L, L + dL, ymin=0, ymax=44/55, facecolor="none", hatch="///", edgecolor=col_gas, lw=1.1, zorder=3)
    ax_low_disp.annotate(r"$\Delta L$", xy=(L + dL/2, 44), xytext=(L + 0.16, 50),
                         arrowprops=dict(arrowstyle="->", color="black", lw=1.1),
                         fontsize=8.0, color="black", ha="left")

    # Labels inside solid blocks (white text for contrast)
    ax_low_disp.text(0.5, 13, "Coal", ha="center", va="center", fontsize=8.0, fontweight="bold", color="white", zorder=5)
    ax_low_disp.text(1.25, 22, "Gas", ha="center", va="center", fontsize=8.0, fontweight="bold", color="white", zorder=5)
    
    ax_low_disp.set_ylabel("Marginal cost ($/MWh)", fontsize=8.5)
    ax_low_disp.set_xlabel("Cumulative capacity (GW)", fontsize=8.5)
    ax_low_disp.set_xlim(0, 2.25)
    ax_low_disp.set_ylim(0, 55)
    ax_low_disp.set_title("(a) Low-MEF: Gas at margin", fontsize=8.5, fontweight="bold", pad=6)
    
    # --- Panel (b): High-MEF (Coal at margin) ---
    # Merit order: Nuclear / VRE baseload (c=12, cap=1.0) -> Coal (c=32, cap=1.0)
    ax_high_disp.step([0, 1.0, 1.0, 2.0, 2.25], [12, 12, 32, 32, 32], where="post", color="black", lw=1.2, zorder=3)
    
    # Solid exact colors (alpha=1.0)
    ax_high_disp.axvspan(0, 1.0, ymin=0, ymax=12/55, facecolor=col_vre, zorder=2)
    ax_high_disp.axvspan(1.0, 1.5, ymin=0, ymax=32/55, facecolor=col_coal, zorder=2)
    ax_high_disp.axvspan(1.5, 2.0, ymin=0, ymax=32/55, facecolor="#FAFAFA", edgecolor=col_coal, ls="--", lw=0.9, zorder=2)
    
    # Demand line L = 1.5
    ax_high_disp.axvline(L, color="black", ls="--", lw=1.1, zorder=4)
    ax_high_disp.text(L - 0.05, 48, "Demand $L$", ha="right", va="center", fontsize=8.0, color="black")
    
    # Marginal pulse delta L (met by Coal)
    ax_high_disp.axvspan(L, L + dL, ymin=0, ymax=32/55, facecolor="none", hatch="///", edgecolor=col_coal, lw=1.1, zorder=3)
    ax_high_disp.annotate(r"$\Delta L$", xy=(L + dL/2, 32), xytext=(L + 0.16, 41),
                          arrowprops=dict(arrowstyle="->", color="black", lw=1.1),
                          fontsize=8.0, color="black", ha="left")

    # Labels inside solid blocks (white text)
    ax_high_disp.text(0.5, 6, "Nuclear / VRE", ha="center", va="center", fontsize=8.0, fontweight="bold", color="white", zorder=5)
    ax_high_disp.text(1.25, 16, "Coal", ha="center", va="center", fontsize=8.0, fontweight="bold", color="white", zorder=5)
    
    ax_high_disp.set_ylabel("Marginal cost ($/MWh)", fontsize=8.5)
    ax_high_disp.set_xlabel("Cumulative capacity (GW)", fontsize=8.5)
    ax_high_disp.set_xlim(0, 2.25)
    ax_high_disp.set_ylim(0, 55)
    ax_high_disp.set_title("(b) High-MEF: Coal at margin", fontsize=8.5, fontweight="bold", pad=6)

    # =========================================================================
    # ROW 2: EMISSIONS ACCOUNTING (AEF VS MEF)
    # =========================================================================
    
    wedge_x = L + 0.09
    theta_gas = 0.434
    theta_coal = 1.023
    
    # --- Panel (c): Low-MEF (MEF < AEF) ---
    mef_low = theta_gas
    aef_low = (1.0 * theta_coal + 0.5 * theta_gas) / L
    
    ax_low_emis.step([0, 1.0, 1.0, 2.0, 2.25], [theta_coal, theta_coal, mef_low, mef_low, mef_low], where="post", color="black", lw=1.2, zorder=4)
    
    # Shaded emissions area (solid exact colors: Coal is Red, Gas is Blue)
    ax_low_emis.fill_between([0, 1.0], [0, 0], [theta_coal, theta_coal], facecolor=col_coal, edgecolor="black", lw=0.8, zorder=2)
    ax_low_emis.fill_between([1.0, 1.5], [0, 0], [mef_low, mef_low], facecolor=col_gas, edgecolor="black", lw=0.8, zorder=2)
    
    # Block labels
    ax_low_emis.text(0.5, 0.45, "Coal emissions", ha="center", va="center", fontsize=7.5, fontweight="bold", color="white", zorder=5)
    ax_low_emis.text(1.25, 0.22, "Gas\nemissions", ha="center", va="center", fontsize=7.5, fontweight="bold", color="white", zorder=5)

    # AEF line across [0, L]: Black dotted line
    ax_low_emis.plot([0, L], [aef_low, aef_low], color="black", ls=":", lw=1.8,
                     path_effects=[pe.withStroke(linewidth=3.0, foreground="white")], zorder=6)
    ax_low_emis.text(1.25, aef_low + 0.05, "AEF", color="black", fontsize=8.0, ha="center", va="bottom", zorder=7)

    # MEF point at margin (black ball with text above it)
    ax_low_emis.plot(L, mef_low, marker="o", color="black", ms=5.0, markeredgecolor="white", markeredgewidth=0.9, zorder=7)
    ax_low_emis.text(L, mef_low + 0.05, "MEF", color="black", fontsize=8.0, ha="center", va="bottom",
                     path_effects=[pe.withStroke(linewidth=2.5, foreground="white")], zorder=8)

    # Demand line L
    ax_low_emis.axvline(L, color="black", ls="--", lw=1.1, zorder=5)

    # Bias arrow & clean label: MEF < AEF (in Black)
    ax_low_emis.annotate("", xy=(wedge_x, mef_low), xytext=(wedge_x, aef_low),
                         arrowprops=dict(arrowstyle="<->", color="black", lw=1.1))
    ax_low_emis.text(wedge_x + 0.04, (aef_low + mef_low)/2,
                     "MEF < AEF",
                     fontsize=7.5, color="black", va="center")

    ax_low_emis.set_ylabel(r"Emission rate (t CO$_2$/MWh)", fontsize=8.5)
    ax_low_emis.set_xlabel("Cumulative capacity (GW)", fontsize=8.5)
    ax_low_emis.set_xlim(0, 2.25)
    ax_low_emis.set_ylim(-0.05, 1.25)
    ax_low_emis.set_title("(c) MEF < AEF", fontsize=8.5, fontweight="bold", pad=6)
    
    # --- Panel (d): High-MEF (MEF > AEF) ---
    mef_high = theta_coal
    aef_high = (0.5 * theta_coal) / L
    
    ax_high_emis.step([0, 1.0, 1.0, 2.0, 2.25], [0, 0, theta_coal, theta_coal, theta_coal], where="post", color="black", lw=1.2, zorder=4)
    
    # Shaded emissions area (solid Coal Red)
    ax_high_emis.fill_between([1.0, 1.5], [0, 0], [theta_coal, theta_coal], facecolor=col_coal, edgecolor="black", lw=0.8, zorder=2)
    
    # Block label (above AEF dotted line)
    ax_high_emis.text(1.25, 0.66, "Coal\nemissions", ha="center", va="center", fontsize=7.5, fontweight="bold", color="white", zorder=5)
    
    # AEF line across [0, L]: Black dotted line
    ax_high_emis.plot([0, L], [aef_high, aef_high], color="black", ls=":", lw=1.8,
                      path_effects=[pe.withStroke(linewidth=3.0, foreground="white")], zorder=6)
    ax_high_emis.text(0.45, aef_high + 0.05, "AEF", color="black", fontsize=8.0, ha="center", va="bottom", zorder=7)
    
    # MEF point at margin (black ball with text above it)
    ax_high_emis.plot(L, mef_high, marker="o", color="black", ms=5.0, markeredgecolor="white", markeredgewidth=0.9, zorder=7)
    ax_high_emis.text(L, mef_high + 0.05, "MEF", color="black", fontsize=8.0, ha="center", va="bottom",
                      path_effects=[pe.withStroke(linewidth=2.5, foreground="white")], zorder=8)

    # Demand line L
    ax_high_emis.axvline(L, color="black", ls="--", lw=1.1, zorder=5)
    
    # Bias arrow & clean label: MEF > AEF (in Black)
    ax_high_emis.annotate("", xy=(wedge_x, aef_high), xytext=(wedge_x, mef_high),
                          arrowprops=dict(arrowstyle="<->", color="black", lw=1.1))
    ax_high_emis.text(wedge_x + 0.04, (aef_high + mef_high)/2,
                      "MEF > AEF",
                      fontsize=7.5, color="black", va="center")

    ax_high_emis.set_ylabel(r"Emission rate (t CO$_2$/MWh)", fontsize=8.5)
    ax_high_emis.set_xlabel("Cumulative capacity (GW)", fontsize=8.5)
    ax_high_emis.set_xlim(0, 2.25)
    ax_high_emis.set_ylim(-0.05, 1.25)
    ax_high_emis.set_title("(d) MEF > AEF", fontsize=8.5, fontweight="bold", pad=6)
    
    outdir = Path("paper/img")
    pp.save(fig, "carbon_system_mechanism", outdir=str(outdir), formats=("pdf", "png"))
    plt.close(fig)
    print("Successfully generated square-shaped carbon_system_mechanism.pdf and png")

if __name__ == "__main__":
    build_figure()
