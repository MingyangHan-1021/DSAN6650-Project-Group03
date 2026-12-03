# Cooperative Kitchen: a Multi-Agent RL Environment

Two agents, a **chef** and an **assistant**, share one kitchen and work together to fill orders: take ingredients from the bins, chop, fry, boil or bake them, plate them, and hand the dishes in at the pass. They share a single team reward but have different skills, so they have to divide the work around shared tools, counters and plates. We compare hand-written baselines, centralized RL (one policy controls both agents) and multi-agent RL (each agent acts on its own observation) on three difficulty levels.

**DSAN 6650 (Reinforcement Learning), Georgetown University, Fall 2026, Group 03:** Mingyang Han, Wenhao Zhou, Zhaoyang Dong.

- **Report:** [`report/main.pdf`](report/main.pdf) (LaTeX source in [`report/`](report/)) · **Slides:** [`report/slides.pptx`](report/slides.pptx)
- **Replay website:** <https://mingyanghan-1021.github.io/DSAN6650-Project-Group03/>, an animation of recorded episodes of every policy
- **Environment reference:** [`docs/environment.md`](docs/environment.md) (rules, actions, observations, recipes, parameters, metrics)

## Results

All methods are evaluated with the same `evaluate()` function on **test seeds 0-19** (the same 20 order streams for every method) with the greedy policy. Each RL method is trained with 3 train seeds (60 test episodes); the baselines use the 20 test episodes. Values are means ± 95% confidence intervals. RL methods use 2M environment steps unless noted.

**Medium** (open kitchen, main experiment)

| Algorithm | Orders completed | Orders expired | Total reward | Revenue | Tip rate | Handoffs |
|---|---|---|---|---|---|---|
| Random | 0.10 ± 0.13 | 8.85 ± 1.27 | -11.29 ± 1.32 | 2.35 ± 2.55 | 0.9% | 5.10 ± 2.02 |
| Rule-based | 5.10 ± 0.72 | 5.00 ± 1.11 | 10.66 ± 2.41 | 114.93 ± 15.25 | 12.8% | 3.50 ± 0.94 |
| Double DQN (centralized) | 4.83 ± 0.45 | 5.15 ± 0.61 | 9.79 ± 1.36 | 108.51 ± 9.21 | 14.9% | 10.77 ± 0.97 |
| **MaskablePPO (centralized)** | **5.60 ± 0.54** | **4.60 ± 0.61** | **12.78 ± 1.70** | **123.54 ± 10.79** | 14.1% | 11.60 ± 1.12 |
| IPPO | 3.62 ± 0.48 | 6.43 ± 0.58 | 6.61 ± 1.38 | 92.15 ± 10.82 | 19.2% | 18.57 ± 2.05 |
| MAPPO | 3.07 ± 0.45 | 6.83 ± 0.61 | 5.39 ± 1.52 | 88.72 ± 11.77 | 18.9% | 17.57 ± 2.27 |
| IPPO, 5M steps, entropy 0.02 | 3.97 ± 0.62 | 6.00 ± 0.63 | 8.37 ± 1.88 | 102.95 ± 13.28 | 18.2% | 16.70 ± 1.77 |
| MAPPO, 5M steps, entropy 0.02 | 3.15 ± 0.43 | 6.75 ± 0.58 | 6.02 ± 1.39 | 92.19 ± 11.52 | 19.6% | 15.65 ± 1.45 |

**Hard** (split kitchen: every handoff goes through a counter; IPPO and MAPPO trained for 3M steps)

| Algorithm | Orders completed | Orders expired | Total reward | Revenue | Tip rate | Handoffs |
|---|---|---|---|---|---|---|
| Random | 0.00 ± 0.00 | 13.90 ± 1.24 | -16.01 ± 1.20 | 0.00 ± 0.00 | 0.0% | 16.25 ± 2.52 |
| Rule-based | 1.40 ± 0.67 | 12.55 ± 1.45 | -6.84 ± 3.04 | 43.56 ± 15.57 | 7.2% | 10.75 ± 2.73 |
| **IPPO** | **2.70 ± 0.34** | **11.82 ± 0.80** | **0.77 ± 1.42** | **82.82 ± 7.44** | 15.7% | 26.08 ± 1.47 |
| MAPPO | 2.22 ± 0.36 | 12.32 ± 0.79 | -3.59 ± 1.58 | 56.32 ± 7.20 | 17.8% | 16.60 ± 1.70 |

All metrics for all configs are in `results/csv/summary.csv`; the figures are in `results/figs/`.

### Findings

1. **When cooperation is forced, learning beats the hand-written scheduler.** On hard, IPPO completes about twice as many orders as the rule-based policy (2.70 vs 1.40, non-overlapping intervals) and turns a negative reward positive.
2. **More handoffs go with better results.** On hard, IPPO makes far more handoffs than MAPPO (26.1 vs 16.6) and completes more orders.
3. **On the open kitchen, the centralized policy is best.** MaskablePPO completes the most orders on medium (5.60, overlapping with the rule-based 5.10); the multi-agent methods stay below 4.
4. **IPPO matches or beats MAPPO in every setting.** The centralized critic did not help in this task.
5. **The multi-agent policies get stuck in a selective local optimum.** On medium they serve few orders but quickly (tip rate about 19% of a possible 20%). Longer training with more exploration barely helps (IPPO 3.62 → 3.97); in the 5M runs one of three IPPO seeds escaped (5.85 orders), so the outcome depends strongly on the seed.
6. **Training budget matters.** With 500k steps, MaskablePPO reached 4.60 orders and Double DQN 2.65; with 2M steps, 5.60 and 4.83.
7. **The learned policies choose a narrow menu.** On hard, IPPO never fries and relies on salads, pots and the oven; MAPPO never uses the pan, pots or oven, so it only makes salads (`results/figs/labor_hard.png`).

**Limitations.** The long runs change two settings at once (steps and entropy). Hard was only trained with the multi-agent methods. All methods see the whole kitchen, so this compares training schemes under full observability. Three train seeds show the seed sensitivity but cannot characterize it. Double DQN resets its training episodes with consecutive seeds starting from the train seed, so its first training episodes reuse the test order streams 0-19 (about 0.3% of its training episodes, during early exploration).

## Installation

```bash
conda create -n kitchen python=3.10 -y
conda activate kitchen
pip install -r requirements.txt -r requirements-train.txt
pytest                # should report 55 passed
```

`requirements.txt` is enough for the environment; `requirements-train.txt` adds PyTorch, Stable-Baselines3, sb3-contrib, PettingZoo and matplotlib.

> **macOS note.** In an Anaconda environment with its own OpenMP runtime (MKL), importing PyTorch can abort with `OMP: Error #15` and training can crash. The pip-only environment above avoids this. `KMP_DUPLICATE_LIB_OK=TRUE` hides the error but is not safe for training.

## Quick start

```python
# Centralized (Gymnasium): one policy picks both agents' actions
from restaurant_env import CentralizedKitchenEnv
env = CentralizedKitchenEnv(config_path="configs/env/medium.yaml")
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step([a0, a1])
mask = env.action_masks()            # legal actions, e.g. for MaskablePPO

# Multi-agent (PettingZoo ParallelEnv): each agent acts on its own observation
from restaurant_env import KitchenParallelEnv
env = KitchenParallelEnv(config_path="configs/env/medium.yaml")
obs, infos = env.reset(seed=0)
while env.agents:
    actions = {a: policy(obs[a], infos[a]["action_mask"]) for a in env.agents}
    obs, rewards, terminations, truncations, infos = env.step(actions)
```

Each agent has 20 actions (0 = wait, s+1 = go to station s and interact). Both agents see the whole kitchen and get the same team reward; `env.state()` gives the global state for a centralized critic. With the same seed and actions, both interfaces produce exactly the same episode.

## Reproducing the results

Every training script reads its hyperparameters from `configs/algo/`, validates on **seeds 1000-1004** to keep the best checkpoint, and evaluates it on the **test seeds 0-19**. Models go to `models/`, results to `results/csv/{name}_{config}.csv`.

```bash
# Baselines (random and rule-based), 20 test seeds x 3 difficulties
python scripts/baselines.py --policy both --config configs/env/easy.yaml \
    configs/env/medium.yaml configs/env/hard.yaml --seeds 0-19
python scripts/convert_baselines.py

# Centralized: MaskablePPO and Double DQN
python scripts/train_centralized.py --config configs/env/medium.yaml --seed 0 --timesteps 2000000
python scripts/train_ddqn.py        --config configs/env/medium.yaml --seed 0 --timesteps 2000000

# Multi-agent: IPPO and MAPPO
python scripts/train_marl.py --algo ippo  --config configs/env/medium.yaml --seed 0
python scripts/train_marl.py --algo mappo --config configs/env/hard.yaml   --seed 0 --timesteps 3000000
python scripts/train_marl.py --algo ippo  --name ippo_long --config configs/env/medium.yaml --seed 0

# All runs in the background (one CPU thread each; progress: tail -n 1 runs/*.log)
bash scripts/run_overnight.sh     # centralized seeds 0-2, hard, long runs
bash scripts/run_more_seeds.sh    # train seeds 1-2 for the hard and long runs

# Figures and summary tables
python scripts/plot_results.py
```

- **Double DQN** flattens the two actions into `a0 * 20 + a1` and masks illegal pairs and same-station conflicts. **MaskablePPO** uses per-agent masks, so conflicts can still happen.
- **IPPO and MAPPO** (`scripts/train_marl.py`) share one actor network across both agents (the agent id tells it which role it plays). They differ only in the critic: IPPO uses the agent's own observation, MAPPO the global state plus the agent id.
- Hyperparameters: 8 parallel environments, 128 steps per rollout, learning rate 3e-4 (annealed), γ = 0.99, GAE λ = 0.95, clip 0.2, entropy 0.01, two hidden layers of 256. The `*_long.yaml` configs use 5M steps and entropy 0.02.
- `plot_results.py` writes `performance_`, `cooperation_`, `labor_` and `learning_{config}.png` to `results/figs/`, and `summary.csv` plus `summary_{config}.md` to `results/csv/`.

## Replay website

`docs/` is a static GitHub Pages site that animates recorded episodes: the two agents moving between stations, what they hold, the cookers, the open orders and an event log, with play / pause, step, speed and a time slider. Episodes are exported to JSON first:

```bash
python scripts/export_replays.py --config medium --seed 0 \
    --policies random maskppo ddqn ippo mappo ippo_long mappo_long
python scripts/export_replays.py --config hard --seed 0 --policies random ippo mappo
python -m http.server -d docs     # preview at http://localhost:8000
```

## The environment in brief

| | Easy | Medium | Hard |
|---|---|---|---|
| Menu | salad, tomato soup, burger | + tomato pasta | + pizza |
| Layout | open | open | split |
| Arrival rate | constant 0.025 | rush 0.07 | rush 0.09 |
| Plates | 8 | 6 | 5 (2 dirty at start) |
| Demand / capacity | 47% | 99% | 172% |

| Agent | Move | Chop | Fry | Wash |
|---|---|---|---|---|
| chef | 2 cells/step | 3 steps | 2 steps | 3 steps |
| assistant | 2 cells/step | 2 steps | 4 steps | 2 steps |

Episodes last 300 steps. In the **open** layout both agents can use every station; in the **split** layout the assistant handles the bins, cutting board, plate rack and sink, the chef handles the pan, pots, oven and pass, and only the three counters and the trash are shared. The shared reward is

```
0.1 × (dish prices + tips) − 1.0 × expired orders − 0.5 × burnt cookers − 0.1 × wasted items + small shaping rewards
```

The full rules, action table, observation layout, recipes, parameters and metrics are in [`docs/environment.md`](docs/environment.md); the baseline method is in [`docs/baselines.md`](docs/baselines.md).

## Project structure

```
restaurant_env/          # simulator core, recipes, layout, orders, rewards, logger,
                         # Gymnasium (centralized_env.py) and PettingZoo (marl_env.py) interfaces
data/                    # recipes.json and layouts/ (open.json, split.json)
configs/env/             # easy / medium / hard
configs/algo/            # maskppo, ddqn, ippo, mappo, ippo_long, mappo_long
scripts/                 # baselines, training, evaluation, plots, replay export
tests/                   # 55 tests: environment, multi-agent interface, baselines, training helpers
models/                  # trained models (3 train seeds per method)
results/
├── csv/                 # one file per algorithm and config, plus summaries
├── curves/              # learning curves of the multi-agent runs
├── figs/                # figures
└── logs/                # example episode logs from scripts/run_random.py
docs/                    # replay website (index.html, replays/), environment.md, baselines.md
report/                  # main.tex, main.pdf, references.bib, figures/, slides.pptx
```