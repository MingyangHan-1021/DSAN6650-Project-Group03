"""Bar chart of orders completed on medium, with 95% confidence intervals (used in the slides).

Values are copied from results/csv/summary_medium.md.
Usage (from the project root):  python scripts/medium_orders.py
Writes results/figs/medium_orders.png.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for f in fm.findSystemFonts():
    if "Inter" in f or "Avenir" in f:
        fm.fontManager.addfont(f)
available = {f.name for f in fm.fontManager.ttflist}
family = next((f for f in ["Avenir", "Inter"] if f in available), "DejaVu Sans")
plt.rcParams.update({"font.family": family, "font.size": 15})

names = ["Random", "Rule", "DDQN", "MaskPPO", "IPPO", "MAPPO"]
means = [0.10, 5.10, 4.83, 5.60, 3.62, 3.07]
ci    = [0.13, 0.72, 0.45, 0.54, 0.48, 0.45]   # 95% CI half-widths
colors = ["#b5b5b5", "#7a7a7a", "#257de0", "#e17d37", "#008c77", "#6a4ce2"]
INK, MUTED, GRID = "#1d3540", "#6b7478", "#e6e6e6"

fig, ax = plt.subplots(figsize=(8.4, 3.9))
x = range(len(names))
ax.bar(x, means, width=0.62, color=colors, zorder=2)
ax.errorbar(x, means, yerr=ci, fmt="none", ecolor=INK, elinewidth=1.4, capsize=5, zorder=3)
for xi, m, e in zip(x, means, ci):
    ax.text(xi, m + e + 0.12, f"{m:.2f}", ha="center", va="bottom",
            fontsize=16, fontweight="bold", color=INK)
ax.set_xticks(list(x), names, fontsize=15, color=INK)
ax.set_ylim(0, 7.2)
ax.set_yticks(range(0, 8))
ax.tick_params(axis="y", colors=MUTED, labelsize=13, length=0)
ax.tick_params(axis="x", length=0, pad=6)
ax.set_ylabel("Orders completed per episode", fontsize=14, color=MUTED, labelpad=8)
ax.set_xlabel("Method (error bars: 95% CI)", fontsize=13, color=MUTED, labelpad=8)
ax.grid(axis="y", color=GRID, linewidth=0.9, zorder=0)
for s in ["top", "right", "left"]:
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color("#cfcfcf")
fig.tight_layout()
out = Path("results/figs"); out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / "medium_orders.png", dpi=300, transparent=True)
print("wrote", out / "medium_orders.png")
