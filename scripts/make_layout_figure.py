"""Draw the kitchen layout with the split-layout zones (report figure).

Usage (from the project root):
    python scripts/make_layout_figure.py data/layouts/split.json
Writes report/figures/kitchen_layout.pdf and .png.
"""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch

layout = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "data/layouts/split.json"))
chef_zone, asst_zone = map(set, layout["zones"])
LABEL = {"lettuce_bin": "lettuce", "tomato_bin": "tomato", "beef_bin": "beef", "bun_bin": "bun",
         "noodle_bin": "noodles", "dough_bin": "dough", "cheese_bin": "cheese",
         "cutting_board": "cutting\nboard", "counter_a": "counter\nA", "counter_b": "counter\nB",
         "counter_c": "counter\nC", "pan": "pan", "plate_rack": "plate\nrack", "sink": "sink",
         "trash": "trash", "pass": "pass", "oven": "oven", "pot_1": "pot 1", "pot_2": "pot 2"}
CHEF, ASST, SHARED = ("#d6e6fa", "#257de0"), ("#fde3cf", "#e0702a"), ("#e6efe2", "#5a8a4a")

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
fig, ax = plt.subplots(figsize=(7.0, 2.9))
SX = 1.45                     # horizontal spacing between columns
W, H = 1.3, 1.35
for s in layout["stations"]:
    x, y = s["pos"]; x *= SX
    n = s["name"]
    if n in chef_zone and n in asst_zone: fill, edge = SHARED
    elif n in chef_zone: fill, edge = CHEF
    else: fill, edge = ASST
    ax.add_patch(FancyBboxPatch((x - W / 2, y - H / 2), W, H, boxstyle="round,pad=0,rounding_size=0.08",
                                facecolor=fill, edgecolor=edge, linewidth=1.2))
    ax.text(x, y, LABEL[n], ha="center", va="center", fontsize=8, color="#1d2b30", linespacing=1.0)
names = {s["name"]: s["pos"] for s in layout["stations"]}
for agent, st, col in [("C", layout["agent_starts"][0], CHEF[1]), ("A", layout["agent_starts"][1], ASST[1])]:
    x, y = names[st]; x *= SX
    ax.scatter([x + 0.55], [y - 0.58], s=150, color=col, zorder=5, edgecolors="white", linewidths=1.2)
    ax.text(x + 0.55, y - 0.58, agent, ha="center", va="center", color="white", fontsize=8,
            fontweight="bold", zorder=6)
ax.set_xlim(-0.75, 6 * SX + 0.75); ax.set_ylim(4.8, -0.8)
ax.set_aspect("equal"); ax.axis("off")
ax.legend(handles=[Patch(facecolor=ASST[0], edgecolor=ASST[1], label="assistant only"),
                   Patch(facecolor=CHEF[0], edgecolor=CHEF[1], label="chef only"),
                   Patch(facecolor=SHARED[0], edgecolor=SHARED[1], label="shared"),
                   plt.Line2D([], [], marker="o", ls="", color="#555555", label="start (C = chef, A = assistant)")],
          loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4, frameon=False, fontsize=8.5,
          handlelength=1.4, columnspacing=1.4)
fig.tight_layout()
out = Path("report/figures"); out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / "kitchen_layout.pdf", bbox_inches="tight")
fig.savefig(out / "kitchen_layout.png", dpi=300, bbox_inches="tight")
print("wrote", out / "kitchen_layout.pdf")
