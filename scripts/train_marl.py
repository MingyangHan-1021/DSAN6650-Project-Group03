"""
IPPO and MAPPO for the cooperative kitchen (single-file PyTorch implementation).

Both agents act on their own observations with a shared actor network (parameter
sharing; the one-hot agent id at the end of each observation tells the network which
role it is playing). Illegal actions are masked out of the policy. The two algorithms
differ only in the critic:

    ippo   V(o_i)        each agent's critic sees only that agent's observation
    mappo  V(s, id_i)    a centralized critic sees the global state (+ the agent id)

Execution is decentralized in both cases: at test time each agent only uses its actor
and its own observation.

During training the policy is validated every `eval_every` updates on the validation
seeds (1000+) and the best model is kept. At the end the best model is evaluated with
the shared evaluate() on the test seeds 0-19 and saved to results/csv/{algo}_{config}.csv.
The learning curve goes to results/curves/{algo}_{config}_seed{seed}.csv.

--name gives a run its own label (default: the algorithm). It is used for the model,
curve and result file names and as the `algo` column in the results, and the
hyperparameters are read from configs/algo/{name}.yaml when that file exists
(otherwise configs/algo/{algo}.yaml). This keeps variants such as longer training
separate from the main runs.

Usage (from the project root):
    python scripts/train_marl.py --algo ippo  --config configs/env/easy.yaml --seed 0
    python scripts/train_marl.py --algo mappo --config configs/env/medium.yaml --seed 0
    python scripts/train_marl.py --algo mappo --config configs/env/medium.yaml --seed 0 --eval-only
    python scripts/train_marl.py --algo ippo --name ippo_long --config configs/env/medium.yaml --seed 0
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from restaurant_env import KitchenParallelEnv  # noqa: E402
from restaurant_env.marl_env import encode_agent_obs  # noqa: E402
from scripts.evaluate import evaluate, save  # noqa: E402

AGENTS = ["chef", "assistant"]
DEFAULTS = {
    "total_timesteps": 1_000_000,   # environment steps (each step = one action per agent)
    "num_envs": 8,
    "n_steps": 128,                 # steps per env per rollout
    "learning_rate": 3.0e-4,
    "anneal_lr": True,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "n_epochs": 4,
    "n_minibatches": 4,
    "clip_range": 0.2,
    "ent_coef": 0.01,
    "vf_coef": 0.5,
    "max_grad_norm": 0.5,
    "hidden_size": 256,
    "eval_every": 10,               # validate every N updates
    "val_seeds": [1000, 1001, 1002, 1003, 1004],
}


# ---------------------------------------------------------------------------
# Networks
# ---------------------------------------------------------------------------
def mlp(inp, hidden, out, out_std):
    def layer(i, o, std=np.sqrt(2)):
        lin = nn.Linear(i, o)
        nn.init.orthogonal_(lin.weight, std)
        nn.init.zeros_(lin.bias)
        return lin
    return nn.Sequential(layer(inp, hidden), nn.Tanh(), layer(hidden, hidden), nn.Tanh(),
                         layer(hidden, out, out_std))


class Agent(nn.Module):
    """Shared actor + critic. The critic input is the agent's own observation (IPPO)
    or the global state plus the agent id (MAPPO)."""

    def __init__(self, obs_dim, critic_dim, n_actions, hidden):
        super().__init__()
        self.actor = mlp(obs_dim, hidden, n_actions, 0.01)
        self.critic = mlp(critic_dim, hidden, 1, 1.0)

    def value(self, critic_in):
        return self.critic(critic_in).squeeze(-1)

    def dist(self, obs, mask):
        logits = self.actor(obs).masked_fill(~mask, -1e8)
        return torch.distributions.Categorical(logits=logits)


def critic_input(algo, obs, state, agent_idx):
    """obs: [..., obs_dim]; state: [..., state_dim]; agent_idx: 0 or 1."""
    if algo == "ippo":
        return obs
    onehot = torch.zeros(*state.shape[:-1], 2)
    onehot[..., agent_idx] = 1.0
    return torch.cat([state, onehot], dim=-1)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def load_hparams(algo, name=None, path=None):
    hp = dict(DEFAULTS)
    if path:
        path = Path(path)
    else:
        by_name = ROOT / "configs" / "algo" / f"{name or algo}.yaml"
        path = by_name if by_name.exists() else ROOT / "configs" / "algo" / f"{algo}.yaml"
    print(f"hyperparameters: {path.relative_to(ROOT) if path.is_absolute() else path}")
    if path.exists():
        hp.update(yaml.safe_load(path.read_text()) or {})
    return hp


def greedy_actions(agent, envs_obs, envs_masks):
    """Deterministic actions for a batch: obs [B, obs_dim], masks [B, n_actions]."""
    with torch.no_grad():
        logits = agent.actor(torch.as_tensor(envs_obs)).masked_fill(
            ~torch.as_tensor(envs_masks), -1e8)
        return logits.argmax(-1).numpy()


def validate(agent, config_path, seeds):
    """Mean total reward and orders completed of the greedy policy on validation seeds."""
    env = KitchenParallelEnv(config_path=config_path)
    rewards, orders = [], []
    for seed in seeds:
        obs, infos = env.reset(seed=seed)
        total = 0.0
        while env.agents:
            o = np.stack([obs[a] for a in AGENTS])
            m = np.stack([infos[a]["action_mask"] for a in AGENTS])
            act = greedy_actions(agent, o, m)
            obs, r, _, _, infos = env.step({a: int(act[i]) for i, a in enumerate(AGENTS)})
            total += r["chef"]
        rewards.append(total)
        orders.append(infos["chef"]["orders_completed"])
    return float(np.mean(rewards)), float(np.mean(orders))


def policy_for_evaluate(agent):
    """Adapt the trained actor to the policy(env) interface of evaluate()."""
    def policy(env):
        core = env.core
        o = np.stack([encode_agent_obs(core, a) for a in (0, 1)])
        m = np.stack([np.array(core.action_mask(a), dtype=bool) for a in (0, 1)])
        return [int(x) for x in greedy_actions(agent, o, m)]
    return policy


def build_agent(env, algo, hidden):
    obs_dim = env.observation_space("chef").shape[0]
    critic_dim = obs_dim if algo == "ippo" else env.state_space.shape[0] + 2
    return Agent(obs_dim, critic_dim, env.action_space("chef").n, hidden)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train(args, hp, model_path, curve_path):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(max(1, torch.get_num_threads()))

    E, T = int(hp["num_envs"]), int(hp["n_steps"])
    envs = [KitchenParallelEnv(config_path=args.config) for _ in range(E)]
    agent = build_agent(envs[0], args.algo, int(hp["hidden_size"]))
    opt = torch.optim.Adam(agent.parameters(), lr=float(hp["learning_rate"]), eps=1e-5)

    obs_dim = envs[0].observation_space("chef").shape[0]
    state_dim = envs[0].state_space.shape[0]
    n_act = envs[0].action_space("chef").n
    A = len(AGENTS)

    # Rollout buffers: [T, E, A, ...]
    b_obs = torch.zeros(T, E, A, obs_dim)
    b_state = torch.zeros(T, E, state_dim)
    b_mask = torch.zeros(T, E, A, n_act, dtype=torch.bool)
    b_act = torch.zeros(T, E, A, dtype=torch.long)
    b_logp = torch.zeros(T, E, A)
    b_val = torch.zeros(T, E, A)
    b_rew = torch.zeros(T, E)
    b_done = torch.zeros(T, E)

    # Training episodes use seeds that never overlap the validation (1000+) or test (0-19) seeds
    episode_seed = [100_000 + args.seed * 10_000 + i * 1_000 for i in range(E)]
    cur_obs, cur_mask, cur_state = [], [], []
    for i, env in enumerate(envs):
        obs, infos = env.reset(seed=episode_seed[i])
        cur_obs.append(np.stack([obs[a] for a in AGENTS]))
        cur_mask.append(np.stack([infos[a]["action_mask"] for a in AGENTS]))
        cur_state.append(env.state())
    ep_return = np.zeros(E)

    n_updates = int(hp["total_timesteps"]) // (E * T)
    best_val, steps = -np.inf, 0
    recent_returns, recent_orders = [], []
    curve_path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(curve_path, "w", newline="")
    writer = csv.DictWriter(fh, fieldnames=["update", "env_steps", "train_return", "train_orders",
                                            "val_reward", "val_orders", "policy_loss",
                                            "value_loss", "entropy", "seconds"])
    writer.writeheader()
    start = time.time()

    for update in range(1, n_updates + 1):
        if hp["anneal_lr"]:
            opt.param_groups[0]["lr"] = (1 - (update - 1) / n_updates) * float(hp["learning_rate"])

        # ---- collect a rollout ----
        for t in range(T):
            o = torch.as_tensor(np.stack(cur_obs))             # [E, A, obs]
            m = torch.as_tensor(np.stack(cur_mask))            # [E, A, n_act]
            s = torch.as_tensor(np.stack(cur_state))           # [E, state]
            with torch.no_grad():
                d = agent.dist(o, m)
                act = d.sample()
                logp = d.log_prob(act)
                val = torch.stack([agent.value(critic_input(args.algo, o[:, i], s, i))
                                   for i in range(A)], dim=1)
            b_obs[t], b_mask[t], b_state[t] = o, m, s
            b_act[t], b_logp[t], b_val[t] = act, logp, val

            for i, env in enumerate(envs):
                obs, r, _, trunc, infos = env.step({a: int(act[i, j]) for j, a in enumerate(AGENTS)})
                b_rew[t, i] = r["chef"]
                ep_return[i] += r["chef"]
                done = trunc["chef"]
                b_done[t, i] = float(done)
                if done:
                    recent_returns.append(ep_return[i])
                    recent_orders.append(infos["chef"]["orders_completed"])
                    ep_return[i] = 0.0
                    episode_seed[i] += 1
                    obs, infos = env.reset(seed=episode_seed[i])
                cur_obs[i] = np.stack([obs[a] for a in AGENTS])
                cur_mask[i] = np.stack([infos[a]["action_mask"] for a in AGENTS])
                cur_state[i] = env.state()
            steps += E

        # ---- GAE (episodes end by time limit; time is part of the observation) ----
        with torch.no_grad():
            o = torch.as_tensor(np.stack(cur_obs))
            s = torch.as_tensor(np.stack(cur_state))
            next_val = torch.stack([agent.value(critic_input(args.algo, o[:, i], s, i))
                                    for i in range(A)], dim=1)
        adv = torch.zeros(T, E, A)
        last = torch.zeros(E, A)
        gamma, lam = float(hp["gamma"]), float(hp["gae_lambda"])
        for t in reversed(range(T)):
            nonterm = (1.0 - b_done[t]).unsqueeze(-1)
            nv = next_val if t == T - 1 else b_val[t + 1]
            delta = b_rew[t].unsqueeze(-1) + gamma * nv * nonterm - b_val[t]
            last = delta + gamma * lam * nonterm * last
            adv[t] = last
        ret = adv + b_val

        # ---- PPO update over (time, env, agent) samples ----
        N = T * E * A
        f_obs = b_obs.reshape(N, obs_dim)
        f_mask = b_mask.reshape(N, n_act)
        f_act, f_logp = b_act.reshape(N), b_logp.reshape(N)
        f_adv, f_ret = adv.reshape(N), ret.reshape(N)
        f_agent = torch.arange(A).repeat(T * E)                         # agent index per sample
        f_state = b_state.unsqueeze(2).expand(T, E, A, state_dim).reshape(N, state_dim)
        if args.algo == "ippo":
            f_crit = f_obs
        else:
            f_crit = torch.cat([f_state, nn.functional.one_hot(f_agent, A).float()], dim=-1)

        mb = N // int(hp["n_minibatches"])
        for _ in range(int(hp["n_epochs"])):
            perm = torch.randperm(N)
            for k in range(0, N, mb):
                idx = perm[k:k + mb]
                d = agent.dist(f_obs[idx], f_mask[idx])
                new_logp = d.log_prob(f_act[idx])
                ratio = (new_logp - f_logp[idx]).exp()
                a = f_adv[idx]
                a = (a - a.mean()) / (a.std() + 1e-8)
                clip = float(hp["clip_range"])
                pg_loss = -torch.min(ratio * a, ratio.clamp(1 - clip, 1 + clip) * a).mean()
                v_loss = 0.5 * ((agent.value(f_crit[idx]) - f_ret[idx]) ** 2).mean()
                entropy = d.entropy().mean()
                loss = pg_loss + float(hp["vf_coef"]) * v_loss - float(hp["ent_coef"]) * entropy
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), float(hp["max_grad_norm"]))
                opt.step()

        # ---- validation and logging ----
        val_reward = val_orders = None
        if update % int(hp["eval_every"]) == 0 or update == n_updates:
            val_reward, val_orders = validate(agent, args.config, hp["val_seeds"])
            if val_reward > best_val:
                best_val = val_reward
                torch.save({"state_dict": agent.state_dict(), "algo": args.algo,
                            "hidden_size": int(hp["hidden_size"]), "train_seed": args.seed}, model_path)
        tr = float(np.mean(recent_returns[-20:])) if recent_returns else float("nan")
        to = float(np.mean(recent_orders[-20:])) if recent_orders else float("nan")
        writer.writerow({"update": update, "env_steps": steps, "train_return": round(tr, 3),
                         "train_orders": round(to, 3),
                         "val_reward": None if val_reward is None else round(val_reward, 3),
                         "val_orders": val_orders,
                         "policy_loss": round(pg_loss.item(), 4), "value_loss": round(v_loss.item(), 4),
                         "entropy": round(entropy.item(), 4), "seconds": round(time.time() - start, 1)})
        fh.flush()
        if val_reward is not None:
            print(f"[{args.name}] update {update}/{n_updates}  steps {steps}  "
                  f"train return {tr:.2f}  orders {to:.2f}  |  val reward {val_reward:.2f}  "
                  f"val orders {val_orders:.2f}  ({time.time() - start:.0f}s)", flush=True)
    fh.close()
    return envs[0]


def load_agent(model_path, env, algo):
    ckpt = torch.load(model_path, map_location="cpu", weights_only=True)
    agent = build_agent(env, algo, ckpt["hidden_size"])
    agent.load_state_dict(ckpt["state_dict"])
    agent.eval()
    return agent


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--algo", required=True, choices=["ippo", "mappo"])
    p.add_argument("--config", default="configs/env/medium.yaml")
    p.add_argument("--name", default=None, help="run label for files and results (default: --algo)")
    p.add_argument("--algo-config", default=None,
                   help="default: configs/algo/{name}.yaml if it exists, else configs/algo/{algo}.yaml")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--timesteps", type=int, default=None, help="override total_timesteps")
    p.add_argument("--eval-only", action="store_true", help="skip training, evaluate the saved model")
    args = p.parse_args()

    args.name = args.name or args.algo
    hp = load_hparams(args.algo, args.name, args.algo_config)
    if args.timesteps is not None:
        hp["total_timesteps"] = args.timesteps
    config_name = Path(args.config).stem
    model_path = ROOT / "models" / f"{args.name}_{config_name}_seed{args.seed}.pt"
    curve_path = ROOT / "results" / "curves" / f"{args.name}_{config_name}_seed{args.seed}.csv"
    model_path.parent.mkdir(parents=True, exist_ok=True)

    env = KitchenParallelEnv(config_path=args.config)
    if not args.eval_only:
        train(args, hp, model_path, curve_path)

    agent = load_agent(model_path, env, args.algo)
    df = evaluate(policy_for_evaluate(agent), args.name, config_name, train_seed=args.seed)
    out = save(df, args.name, config_name)
    cols = ["total_reward", "revenue", "orders_completed", "orders_expired", "handoffs"]
    print(df[cols].agg(["mean", "std"]).round(2))
    print(f"model: {model_path}\nsaved {len(df)} rows to {out}")


if __name__ == "__main__":
    main()