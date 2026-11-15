"""
Unified evaluation: run a policy on fixed seeds and save one row per episode.

Every algorithm (baselines, centralized, multi-agent) should be evaluated through
evaluate(), so all result files share the same columns.

policy(env) -> [chef_action, assistant_action]
    `env` is a CentralizedKitchenEnv. A policy can use env.action_masks(), env.core,
    or the latest observation stored in env.last_obs.

Output: results/csv/{algo}_{config}.csv, one row per (train_seed, eval_seed).

Usage (from the project root):
    python scripts/evaluate.py --config medium      # evaluates the random baseline as a check
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from restaurant_env import CentralizedKitchenEnv  # noqa: E402

EVAL_SEEDS = list(range(20))
INTERACTIONS = ["take", "add_to_plate", "take_plate", "pick", "place", "plate_from_counter",
                "food_onto_plate", "chop", "fry", "cooker_add", "cooker_collect",
                "cooker_clean", "wash", "trash", "deliver"]


def evaluate(policy, algo, config, train_seed=-1, seeds=EVAL_SEEDS):
    """Run `policy` once per evaluation seed and return a DataFrame (one row per episode).

    algo:        algorithm name, e.g. "random", "rule", "maskppo", "ddqn"
    config:      "easy", "medium" or "hard" (reads configs/env/{config}.yaml)
    train_seed:  training seed of the model; -1 for policies that are not trained
    """
    env = CentralizedKitchenEnv(config_path=f"configs/env/{config}.yaml")
    rows = []
    for seed in seeds:
        obs, info = env.reset(seed=seed)
        env.last_obs = obs
        total, done = 0.0, False
        while not done:
            action = policy(env)
            obs, r, terminated, truncated, info = env.step(action)
            env.last_obs = obs
            total += r
            done = terminated or truncated
        row = {"algo": algo, "config": config, "train_seed": train_seed,
               "eval_seed": seed, "total_reward": total}
        for k, v in info.items():
            if k in ("events", "log", "t"):
                continue
            if k.endswith("_actions"):          # a0_actions / a1_actions -> a0_act_chop, ...
                prefix = k.split("_")[0]
                for name in INTERACTIONS:
                    row[f"{prefix}_act_{name}"] = v.get(name, 0)
            else:
                row[k] = v
        rows.append(row)
    return pd.DataFrame(rows)


def save(df, algo, config, out_dir="results/csv"):
    """Save to results/csv/{algo}_{config}.csv and return the path.
    Rows from other train seeds already in the file are kept; rows with the
    same train seed are replaced."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{algo}_{config}.csv")
    if os.path.exists(path):
        old = pd.read_csv(path)
        old = old[~old["train_seed"].isin(df["train_seed"].unique())]
        df = pd.concat([old, df], ignore_index=True)
    df.to_csv(path, index=False)
    return path


def obs_mask_policy(fn):
    """Adapt a policy(obs, mask) function to the policy(env) interface used by evaluate()."""
    return lambda env: fn(env.last_obs, env.action_masks())


def make_random_policy(seed=0):
    rng = np.random.default_rng(seed)

    def policy(env):
        m = env.action_masks()
        n = env.core.n_actions
        return [int(rng.choice(np.flatnonzero(m[:n]))), int(rng.choice(np.flatnonzero(m[n:])))]
    return policy


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="medium", choices=["easy", "medium", "hard"])
    args = p.parse_args()
    df = evaluate(make_random_policy(), "random", args.config)
    path = save(df, "random", args.config)
    cols = ["total_reward", "revenue", "orders_completed", "orders_expired", "handoffs"]
    print(df[cols].agg(["mean", "std"]).round(2))
    print(f"saved {len(df)} rows to {path}")
