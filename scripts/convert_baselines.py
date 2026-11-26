"""
Convert baselines.py output (results/csv/baselines_{random,rule}.csv) into the
standard evaluate() format: results/csv/{algo}_{config}.csv, one file per config.

Usage (from the project root):
    python scripts/convert_baselines.py
"""
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate import INTERACTIONS, save  # noqa: E402

# Column order of the standard format, taken from a file evaluate() wrote
TEMPLATE = "results/csv/maskppo_medium.csv"


def convert(src):
    raw = pd.read_csv(src)
    df = pd.DataFrame({
        "algo": raw["policy"],
        "config": raw["config"].map(lambda c: os.path.splitext(os.path.basename(str(c)))[0]),
        "train_seed": -1,
        "eval_seed": raw["seed"],
    })
    for col in raw.columns:
        if col.endswith("_actions"):                 # a0_actions -> a0_act_chop, ...
            prefix = col.split("_")[0]
            parsed = raw[col].map(json.loads)
            for name in INTERACTIONS:
                df[f"{prefix}_act_{name}"] = parsed.map(lambda d: d.get(name, 0))
        elif col not in ("policy", "config", "seed", "tag"):
            df[col] = raw[col]
    return df


if __name__ == "__main__":
    cols = list(pd.read_csv(TEMPLATE, nrows=0).columns)
    for algo in ("random", "rule"):
        df = convert(f"results/csv/baselines_{algo}.csv")
        missing = set(cols) - set(df.columns)
        assert not missing, f"missing columns: {missing}"
        df = df[cols]                                # same columns and order as evaluate()
        for config, part in df.groupby("config"):
            path = save(part.reset_index(drop=True), algo, config)
            print(f"{path}: {len(part)} rows, "
                  f"orders_completed mean {part['orders_completed'].mean():.2f}")