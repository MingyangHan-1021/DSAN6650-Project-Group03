"""
Export episode replays for the website (docs/).

Runs one episode per policy and writes every step of the kitchen to JSON, so the
static replay page (docs/index.html) can animate it without running any model.

    docs/replays/{policy}_{config}_seed{seed}.json   one episode
    docs/replays/index.json                         list of all exported replays

Usage (from the project root):
    python scripts/export_replays.py --config medium --seed 0 --policies random maskppo ddqn ippo mappo
    python scripts/export_replays.py --config hard --seed 0 --policies random mappo --train-seed 1

--seed is the evaluation seed (which order stream is replayed); --train-seed picks the
saved model models/{policy}_{config}_seed{train_seed}.*
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from restaurant_env import CentralizedKitchenEnv  # noqa: E402
from restaurant_env.core import C_BURNT, C_COOKING, C_DONE, COOKER_STATE_NAMES  # noqa: E402

OUT_DIR = ROOT / "docs" / "replays"
LABELS = {"random": "Random", "rule": "Rule-based", "ddqn": "Double DQN",
          "maskppo": "MaskablePPO", "ippo": "IPPO", "mappo": "MAPPO",
          "ippo_long": "IPPO (5M)", "mappo_long": "MAPPO (5M)"}


# ---------------------------------------------------------------------------
# Policies: every builder returns policy(env) -> [chef_action, assistant_action]
# ---------------------------------------------------------------------------
def build_policy(name, config, train_seed):
    if name == "random":
        from scripts.evaluate import make_random_policy
        return make_random_policy(0)
    if name in ("maskppo", "ddqn"):
        from scripts.eval_centralized import ddqn_policy, maskppo_policy
        from scripts.evaluate import obs_mask_policy
        ext = "zip" if name == "maskppo" else "pt"
        path = ROOT / "models" / f"{name}_{config}_seed{train_seed}.{ext}"
        fn = maskppo_policy(str(path)) if name == "maskppo" else ddqn_policy(str(path))
        return obs_mask_policy(fn)
    if name in ("ippo", "mappo", "ippo_long", "mappo_long"):
        from restaurant_env import KitchenParallelEnv
        from scripts.train_marl import load_agent, policy_for_evaluate
        path = ROOT / "models" / f"{name}_{config}_seed{train_seed}.pt"
        env = KitchenParallelEnv(config_path=str(ROOT / "configs" / "env" / f"{config}.yaml"))
        return policy_for_evaluate(load_agent(path, env, name.split("_")[0]))
    raise ValueError(f"unknown policy {name}")


# ---------------------------------------------------------------------------
# Frame encoding
# ---------------------------------------------------------------------------
def item_json(core, it):
    if it is None:
        return None
    if it.kind == "food":
        return {"type": "food", "comp": it.comp, "label": core.book.comp_name(it.comp)}
    return {"type": "plate", "comps": list(it.contents), "label": core._item_name(it)}


def agent_xy(core, a):
    """Agent position on the grid; interpolated while walking."""
    L = core.layout
    x0, y0 = L.pos[core.pos[a]]
    task = core.task[a]
    if task is None or task.arrived:
        return float(x0), float(y0)
    x1, y1 = L.pos[task.target]
    total = L.travel_time(core.pos[a], task.target, core.cfg.agents[a]["move_speed"])
    p = 1.0 - task.travel / total if total else 1.0
    return x0 + (x1 - x0) * p, y0 + (y1 - y0) * p


def frame_json(core, total_reward, events):
    L, book = core.layout, core.book
    agents = []
    for a in range(2):
        task = core.task[a]
        x, y = agent_xy(core, a)
        agents.append({
            "x": round(x, 3), "y": round(y, 3),
            "holding": item_json(core, core.holding[a]),
            "task": None if task is None else task.kind,
            "target": None if task is None else task.target,
            "working": bool(task is not None and task.arrived),
        })
    cookers = {}
    for s, c in core.cookers.items():
        if c.status == C_COOKING:
            prog = 1.0 - c.remaining / max(c.total, 1)
        elif c.status == C_DONE:
            prog = c.done_for / max(core.cfg.burn_after, 1)     # 0 -> 1 = about to burn
        else:
            prog = 0.0
        cookers[s] = {"status": COOKER_STATE_NAMES[c.status], "comps": list(c.contents),
                      "output": c.output, "progress": round(prog, 3)}
    pmax = core.cfg.orders["patience_max"]
    orders = [{
        "id": o.oid,
        "dishes": [book.dish_name(d) for d, n in o.remaining.items() for _ in range(n)],
        "left": o.deadline_t - core.t,
        "frac": round(max(0.0, (o.deadline_t - core.t) / pmax), 3),
    } for o in sorted(core.open_orders, key=lambda o: o.deadline_t)]
    s = core.summary()
    return {
        "t": core.t,
        "agents": agents,
        "counters": {k: item_json(core, v) for k, v in core.counter.items()},
        "cookers": cookers,
        "plates": {"clean": core.clean_plates, "dirty": core.sink_dirty, "returning": len(core.returning)},
        "orders": orders,
        "stats": {"completed": s["orders_completed"], "expired": s["orders_expired"],
                  "arrived": s["orders_arrived"], "revenue": round(s["revenue"], 2),
                  "reward": round(total_reward, 2), "handoffs": s["handoffs"],
                  "burnt": s["burnt"]},
        "events": events,
    }


def describe(ev, names):
    """Short human-readable line for the event ticker."""
    who = {"chef": "Chef", "assistant": "Assistant"}.get(ev["agent"], ev["agent"])
    kind, st, d = ev["event"], ev["station"], ev["detail"]
    text = {
        "take": f"{who} takes {d}", "take_plate": f"{who} takes a plate",
        "chop": f"{who} chops {d}", "fry": f"{who} fries {d}",
        "place": f"{who} puts {d} on {st}", "pick": f"{who} picks up {d} from {st}",
        "plate_from_counter": f"{who} plates {d} from {st}",
        "food_onto_plate": f"{who} adds {d} to the plate on {st}",
        "add_to_plate": f"{who} adds {d} to the plate",
        "cooker_add": f"{who} puts {d} into {st}", "cooker_collect": f"{who} collects {d} from {st}",
        "cooker_clean": f"{who} cleans {st}", "wash": f"{who} washes a plate",
        "trash": f"{who} throws away {d}", "deliver": f"{who} serves {d}",
        "cooker_done": f"{st}: {d} is ready", "burnt": f"{st}: {d} burnt!",
        "order_arrived": f"New {d}", "order_completed": f"Completed {d}",
        "order_expired": f"Expired {d}",
    }.get(kind)
    if text is None:
        return None
    level = {"burnt": "bad", "order_expired": "bad", "trash": "bad",
             "order_completed": "good", "deliver": "good"}.get(kind, "info")
    return {"text": text, "level": level}


# ---------------------------------------------------------------------------
def export_one(policy_name, config, seed, train_seed):
    env = CentralizedKitchenEnv(config_path=str(ROOT / "configs" / "env" / f"{config}.yaml"))
    policy = build_policy(policy_name, config, train_seed)
    obs, _ = env.reset(seed=seed)
    env.last_obs = obs
    core = env.core
    names = core.layout.names
    first = [e for e in (describe(ev, names) for ev in core.step_log) if e]
    frames = [frame_json(core, 0.0, first)]
    total, done = 0.0, False
    while not done:
        obs, r, terminated, truncated, info = env.step(policy(env))
        env.last_obs = obs
        total += r
        done = terminated or truncated
        events = [e for e in (describe(ev, names) for ev in info["log"]) if e]
        frames.append(frame_json(core, total, events))

    L = core.layout
    meta = {
        "policy": policy_name, "label": LABELS.get(policy_name, policy_name),
        "config": config, "seed": seed,
        "train_seed": None if policy_name == "random" else train_seed,
        "episode_length": core.cfg.episode_length,
        "layout": {"name": L.name,
                   "width": max(p[0] for p in L.pos) + 1, "height": max(p[1] for p in L.pos) + 1,
                   "stations": [{"name": s["name"], "kind": s["kind"], "x": s["pos"][0], "y": s["pos"][1],
                                 "ingredient": s.get("ingredient"),
                                 "zone": [bool(L.allowed[0][i]), bool(L.allowed[1][i])]}
                                for i, s in enumerate(L.stations)]},
        "agents": [a["name"] for a in core.cfg.agents],
        "menu": [core.book.dish_name(d) for d in core.book.menu],
        "n_plates": core.cfg.n_plates,
        "final": {k: frames[-1]["stats"][k] for k in frames[-1]["stats"]},
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{policy_name}_{config}_seed{seed}.json"
    path.write_text(json.dumps({"meta": meta, "frames": frames}, separators=(",", ":")))
    return path, meta


def update_index():
    entries = []
    for p in sorted(OUT_DIR.glob("*_seed*.json")):
        meta = json.loads(p.read_text())["meta"]
        entries.append({"file": f"replays/{p.name}", "policy": meta["policy"], "label": meta["label"],
                        "config": meta["config"], "seed": meta["seed"], "final": meta["final"]})
    order = list(LABELS)
    entries.sort(key=lambda e: (["easy", "medium", "hard"].index(e["config"]) if e["config"] in
                                ("easy", "medium", "hard") else 9,
                                order.index(e["policy"]) if e["policy"] in order else 99, e["seed"]))
    (OUT_DIR / "index.json").write_text(json.dumps(entries, indent=1))
    return len(entries)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="medium", choices=["easy", "medium", "hard"])
    p.add_argument("--seed", type=int, default=0, help="evaluation seed (order stream)")
    p.add_argument("--train-seed", type=int, default=0, help="which saved model to load")
    p.add_argument("--policies", nargs="+", default=["random", "maskppo", "ddqn", "ippo", "mappo"],
                   choices=["random", "maskppo", "ddqn", "ippo", "mappo", "ippo_long", "mappo_long"])
    args = p.parse_args()
    for name in args.policies:
        try:
            path, meta = export_one(name, args.config, args.seed, args.train_seed)
        except FileNotFoundError as e:
            print(f"skip {name}: {e}")
            continue
        f = meta["final"]
        print(f"{path.relative_to(ROOT)}: completed {f['completed']}/{f['arrived']}, "
              f"revenue {f['revenue']}, reward {f['reward']}")
    print(f"index: {update_index()} replays in docs/replays/index.json")


if __name__ == "__main__":
    main()