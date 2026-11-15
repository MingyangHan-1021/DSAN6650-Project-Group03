"""
Re-evaluate saved centralized models on the test seeds (0-19) without retraining.

Usage (from the project root):
    python scripts/eval_centralized.py --algo maskppo --config medium --seed 0
    python scripts/eval_centralized.py --algo ddqn --config medium --seed 0
"""
import argparse
import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.evaluate import evaluate, obs_mask_policy, save  # noqa: E402
from scripts.train_ddqn import decode_action, joint_mask  # noqa: E402


def maskppo_policy(path):
    from sb3_contrib import MaskablePPO
    model = MaskablePPO.load(path)
    return lambda obs, mask: model.predict(obs, action_masks=mask, deterministic=True)[0]


def ddqn_policy(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    obs_dim, n, hidden = ckpt["obs_dim"], ckpt["n"], ckpt["hidden_size"]
    # Same architecture as make_network() in train_ddqn.py
    net = nn.Sequential(nn.Linear(obs_dim, hidden), nn.ReLU(),
                        nn.Linear(hidden, hidden), nn.ReLU(),
                        nn.Linear(hidden, n * n))
    net.load_state_dict(ckpt["state_dict"])
    net.eval()

    def policy(obs, mask):
        with torch.no_grad():
            q = net(torch.as_tensor(obs, dtype=torch.float32))
            q = q.masked_fill(~torch.as_tensor(joint_mask(mask, n)), -torch.inf)
            return decode_action(int(q.argmax().item()), n)
    return policy


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--algo", required=True, choices=["maskppo", "ddqn"])
    p.add_argument("--config", default="medium", choices=["easy", "medium", "hard"])
    p.add_argument("--seed", type=int, default=0, help="training seed of the saved model")
    args = p.parse_args()

    ext = "zip" if args.algo == "maskppo" else "pt"
    path = f"models/{args.algo}_{args.config}_seed{args.seed}.{ext}"
    fn = maskppo_policy(path) if args.algo == "maskppo" else ddqn_policy(path)

    df = evaluate(obs_mask_policy(fn), args.algo, args.config, train_seed=args.seed)
    out = save(df, args.algo, args.config)
    cols = ["total_reward", "revenue", "orders_completed", "orders_expired", "handoffs"]
    print(df[cols].agg(["mean", "std"]).round(2))
    print(f"saved {len(df)} rows to {out}")


if __name__ == "__main__":
    main()