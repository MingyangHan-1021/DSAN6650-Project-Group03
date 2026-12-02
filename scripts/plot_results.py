"""
Plot and summarize all evaluation results.

Reads every results/csv/{algo}_{config}.csv written by evaluate() and every learning
curve in results/curves/, and writes:

    results/csv/summary.csv            mean, std and 95% CI per algorithm and config
    results/csv/summary_{config}.md    the main metrics as a Markdown table (for the report)
    results/figs/performance_{config}.png   orders completed / expired / total reward
    results/figs/cooperation_{config}.png   handoffs / conflicts / idle steps
    results/figs/labor_{config}.png         who does which job (chef vs assistant)
    results/figs/learning_{config}.png      validation curves of the trained methods

Every number is averaged over all episodes of an algorithm: train seeds x test seeds 0-19.
Error bars are 95% confidence intervals of the mean.

Usage (from the project root):
    python scripts/plot_results.py
"""
from __future__ import annotations

import glob
import os

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

CSV_DIR, CURVE_DIR, FIG_DIR = "results/csv", "results/curves", "results/figs"
CONFIGS = ["easy", "medium", "hard"]

# Fixed order and fixed colors: an algorithm keeps its color in every figure.
# Baselines are neutral grays; the trained methods take the categorical slots in order.
ALGOS = ["random", "rule", "ddqn", "maskppo", "ippo", "mappo", "ippo_long", "mappo_long"]
LABELS = {"random": "Random", "rule": "Rule-based", "ddqn": "Double DQN",
          "maskppo": "MaskablePPO", "ippo": "IPPO", "mappo": "MAPPO",
          "ippo_long": "IPPO (5M)", "mappo_long": "MAPPO (5M)"}
COLORS = {"random": "#b5b5b5", "rule": "#7a7a7a", "ddqn": "#257de0",
          "maskppo": "#f47230", "ippo": "#00b894", "mappo": "#6a4ce2",
          "ippo_long": "#008a17", "mappo_long": "#ee7fac"}
AGENT_COLORS = {"chef": "#257de0", "assistant": "#f47230"}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

METRICS = {   # column -> (title, higher is better)
    "orders_completed": ("Orders completed", True),
    "orders_expired": ("Orders expired", False),
    "total_reward": ("Total reward", True),
    "revenue": ("Revenue", True),
    "avg_tip_rate": ("Average tip rate", True),
    "avg_completion_time": ("Avg. completion time (steps)", False),
    "handoffs": ("Handoffs", None),
    "conflicts": ("Conflicts", False),
    "burnt": ("Burnt cookers", False),
    "wasted": ("Wasted items", False),
}
YLABELS = {   # y-axis label with units for each bar panel
    "orders_completed": "orders per episode",
    "orders_expired": "orders per episode",
    "total_reward": "shaped reward per episode",
    "revenue": "revenue per episode (menu price units)",
    "avg_tip_rate": "tip rate (% of price)",
    "avg_completion_time": "steps per order",
    "handoffs": "handoffs per episode",
    "conflicts": "conflicts per episode",
    "burnt": "burnt cookers per episode",
    "wasted": "items per episode",
    "idle_steps": "idle steps per agent per episode",
}
SMOOTH = 5   # validation points averaged in the learning curves
JOBS = ["take", "chop", "fry", "cooker_add", "cooker_collect", "take_plate",
        "plate_from_counter", "wash", "deliver"]


def style():
    plt.rcParams.update({
        "font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12, "axes.titleweight": "bold",
        "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "axes.titlecolor": TEXT,
        "xtick.color": MUTED, "ytick.color": MUTED, "text.color": TEXT,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
        "legend.frameon": False,
    })


def load_results() -> pd.DataFrame:
    frames = []
    for path in glob.glob(os.path.join(CSV_DIR, "*.csv")):
        name = os.path.basename(path)[:-4]
        if "_" not in name:
            continue
        algo, config = name.rsplit("_", 1)
        if algo in ALGOS and config in CONFIGS:
            frames.append(pd.read_csv(path))
    if not frames:
        raise SystemExit(f"no results found in {CSV_DIR}/{{algo}}_{{config}}.csv")
    df = pd.concat(frames, ignore_index=True)
    df["idle_steps"] = (df["a0_idle_steps"] + df["a1_idle_steps"]) / 2
    return df


def ci95(x) -> float:
    x = np.asarray(x, dtype=float)
    return 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (config, algo), g in df.groupby(["config", "algo"]):
        row = {"config": config, "algo": algo, "episodes": len(g),
               "train_seeds": g["train_seed"].nunique()}
        for m in list(METRICS) + ["idle_steps"]:
            row[f"{m}_mean"] = g[m].mean()
            row[f"{m}_std"] = g[m].std(ddof=1)
            row[f"{m}_ci95"] = ci95(g[m])
        rows.append(row)
    out = pd.DataFrame(rows)
    out["order"] = out["algo"].map(ALGOS.index)
    return out.sort_values(["config", "order"]).drop(columns="order")


def markdown_table(summary: pd.DataFrame, config: str) -> str:
    cols = ["orders_completed", "orders_expired", "total_reward", "revenue",
            "avg_tip_rate", "handoffs"]
    head = "| Algorithm | Episodes | " + " | ".join(METRICS[c][0] for c in cols) + " |"
    lines = [head, "|" + "---|" * (len(cols) + 2)]
    for _, r in summary[summary["config"] == config].iterrows():
        cells = []
        for c in cols:
            fmt = "{:.2f}" if c != "avg_tip_rate" else "{:.1%}"
            cells.append(f"{fmt.format(r[c + '_mean'])} ± {fmt.format(r[c + '_ci95'])}")
        lines.append(f"| {LABELS[r['algo']]} | {r['episodes']} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n\nValues are means ± 95% CI over all episodes (train seeds × test seeds 0–19).\n"


def bar_panel(ax, summary, config, metric, title, better):
    s = summary[summary["config"] == config]
    x = np.arange(len(s))
    means, errs = s[f"{metric}_mean"].to_numpy(), s[f"{metric}_ci95"].to_numpy()
    colors = [COLORS[a] for a in s["algo"]]
    ax.bar(x, means, width=0.68, color=colors, edgecolor="white", linewidth=2, zorder=2)
    ax.errorbar(x, means, yerr=errs, fmt="none", ecolor=TEXT, elinewidth=1, capsize=3, zorder=3)
    ax.axhline(0, color=MUTED, linewidth=0.8, zorder=1)
    # Set the y-range by hand: if every value is 0 (e.g. no orders completed on hard),
    # matplotlib collapses the axis and the value labels end up far outside the figure.
    top = max(0.0, float(np.nanmax(means + errs))) if len(means) else 1.0
    bottom = min(0.0, float(np.nanmin(means - errs))) if len(means) else 0.0
    span = (top - bottom) or 1.0
    ax.set_ylim(bottom - (0.15 * span if bottom < 0 else 0), top + 0.15 * span)
    for xi, m, e in zip(x, means, errs):
        y = m + e + 0.03 * span if m >= 0 else m - e - 0.03 * span
        ax.text(xi, y, f"{m:.2f}", ha="center", va="bottom" if m >= 0 else "top",
                fontsize=10, color=TEXT, clip_on=True)
    ax.set_xticks(x, [LABELS[a] for a in s["algo"]], rotation=30, ha="right")
    ax.set_ylabel(YLABELS.get(metric, ""))
    ax.grid(axis="x", visible=False)
    arrow = "" if better is None else ("  (higher is better)" if better else "  (lower is better)")
    ax.set_title(title + arrow, loc="left")


def plot_bars(summary, config, metrics, path, suptitle):
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.8 * len(metrics), 4.4))
    for ax, m in zip(np.atleast_1d(axes), metrics):
        title, better = METRICS.get(m, ("Idle steps per agent", False))
        bar_panel(ax, summary, config, m, title, better)
    fig.suptitle(suptitle, x=0.01, ha="left", fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_labor(df, config, path):
    """For each algorithm: how often the chef and the assistant did each job (mean per episode)."""
    algos = [a for a in ALGOS if a in set(df.loc[df["config"] == config, "algo"])]
    fig, axes = plt.subplots(1, len(algos), figsize=(3.6 * len(algos), 4.4), sharey=True)
    for ax, algo in zip(np.atleast_1d(axes), algos):
        g = df[(df["config"] == config) & (df["algo"] == algo)]
        y = np.arange(len(JOBS))
        chef = np.array([g[f"a0_act_{j}"].mean() for j in JOBS])
        asst = np.array([g[f"a1_act_{j}"].mean() for j in JOBS])
        ax.barh(y, chef, height=0.7, color=AGENT_COLORS["chef"], edgecolor="white",
                linewidth=2, label="chef")
        ax.barh(y, asst, left=chef, height=0.7, color=AGENT_COLORS["assistant"],
                edgecolor="white", linewidth=2, label="assistant")
        ax.set_yticks(y, [j.replace("_", " ") for j in JOBS])
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", visible=True)
        ax.set_title(LABELS[algo], loc="left")
        ax.set_xlabel("actions per episode")
    np.atleast_1d(axes)[0].set_ylabel("job")
    np.atleast_1d(axes)[0].legend(loc="lower right", bbox_to_anchor=(1.0, 1.08), ncol=2,
                                  fontsize=10)
    fig.legend(*np.atleast_1d(axes)[0].get_legend_handles_labels(), loc="upper right",
               ncol=2, fontsize=11)
    np.atleast_1d(axes)[0].get_legend().remove()
    fig.suptitle(f"Division of labor ({config})", x=0.01, ha="left", fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_learning(config, path) -> bool:
    files = glob.glob(os.path.join(CURVE_DIR, f"*_{config}_seed*.csv"))
    if not files:
        return False
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for algo in ALGOS:
        runs = [pd.read_csv(f) for f in sorted(files)
                if os.path.basename(f).startswith(f"{algo}_{config}_seed")]
        runs = [r.dropna(subset=["val_orders"]) for r in runs]
        runs = [r for r in runs if len(r)]
        if not runs:
            continue
        n = min(len(r) for r in runs)
        steps = runs[0]["env_steps"].to_numpy()[:n]
        # Each validation point uses only 5 episodes, so smooth with a rolling mean
        vals = np.stack([r["val_orders"].rolling(SMOOTH, min_periods=1).mean().to_numpy()[:n]
                         for r in runs])
        mean = vals.mean(0)
        ax.plot(steps, mean, color=COLORS[algo], linewidth=2,
                label=f"{LABELS[algo]} ({len(runs)} seed{'s' if len(runs) > 1 else ''})")
        if len(runs) > 1:
            ax.fill_between(steps, vals.min(0), vals.max(0), color=COLORS[algo], alpha=0.18,
                            linewidth=0)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1e6:.1f}"))
    ax.set_xlabel("environment steps (millions)")
    ax.set_ylabel("orders completed per episode\n(validation seeds)")
    ax.set_title(f"Learning curves ({config})", loc="left", pad=24)
    ax.text(0, 1.0, f"Line = mean over train seeds, band = min–max, rolling mean of {SMOOTH} validations",
            transform=ax.transAxes, fontsize=10, color=MUTED, va="bottom")
    ax.legend(loc="upper left", fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return True


def main():
    style()
    os.makedirs(FIG_DIR, exist_ok=True)
    df = load_results()
    summary = summarize(df)
    summary.to_csv(os.path.join(CSV_DIR, "summary.csv"), index=False)
    print(f"wrote {CSV_DIR}/summary.csv")

    for config in CONFIGS:
        if config not in set(df["config"]):
            continue
        with open(os.path.join(CSV_DIR, f"summary_{config}.md"), "w") as f:
            f.write(markdown_table(summary, config))
        plot_bars(summary, config, ["orders_completed", "orders_expired", "total_reward"],
                  os.path.join(FIG_DIR, f"performance_{config}.png"), f"Performance ({config})")
        plot_bars(summary, config, ["handoffs", "conflicts", "idle_steps"],
                  os.path.join(FIG_DIR, f"cooperation_{config}.png"), f"Cooperation ({config})")
        plot_labor(df, config, os.path.join(FIG_DIR, f"labor_{config}.png"))
        made = plot_learning(config, os.path.join(FIG_DIR, f"learning_{config}.png"))
        algos = ", ".join(LABELS[a] for a in ALGOS if a in set(df.loc[df["config"] == config, "algo"]))
        print(f"{config}: {algos}" + ("" if made else "  (no learning curves)"))
    print(f"figures in {FIG_DIR}/")


if __name__ == "__main__":
    main()
