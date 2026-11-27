# Cooperative Kitchen: a Multi-Agent RL Environment

Two agents, a **chef** and an **assistant**, share one kitchen and work together to fill orders: take ingredients from the bins, chop, fry, boil or bake them, plate them, and hand the dishes in at the pass. They share a single team reward and have to divide the work around shared tools, counters and plates.

The project compares hand-written baselines, centralized RL (one policy controls both agents) and multi-agent RL (each agent acts on its own observation) on three difficulty levels. **Replay website: <https://mingyanghan-1021.github.io/DSAN6650-Project-Group03/>**, an interactive animation of recorded episodes of every policy (see [Replay website](#replay-website)).

## Installation

Use a fresh environment that installs everything from pip:

```bash
conda create -n kitchen python=3.10 -y
conda activate kitchen
pip install -r requirements.txt -r requirements-train.txt
pytest                # should report 55 passed
```

`requirements.txt` is enough for the environment itself; `requirements-train.txt` adds PyTorch, Stable-Baselines3, sb3-contrib, PettingZoo and matplotlib for training and plotting.

> **macOS note.** In an Anaconda environment that already has its own OpenMP runtime (MKL), importing PyTorch can abort with `OMP: Error #15`, and training can crash with a segmentation fault. A pip-only environment such as the one above avoids this. Setting `KMP_DUPLICATE_LIB_OK=TRUE` hides the error but is not safe for training.

## Quick start

Centralized interface (Gymnasium): one policy picks both agents' actions.

```python
from restaurant_env import CentralizedKitchenEnv

env = CentralizedKitchenEnv(config_path="configs/env/medium.yaml")
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step([a0, a1])   # one action per agent
mask = env.action_masks()     # legal actions, e.g. for MaskablePPO
print(env.render())           # text view of the kitchen
```

Multi-agent interface (PettingZoo `ParallelEnv`): each agent acts on its own observation.

```python
from restaurant_env import KitchenParallelEnv

env = KitchenParallelEnv(config_path="configs/env/medium.yaml")
obs, infos = env.reset(seed=0)
while env.agents:
    actions = {a: policy(obs[a], infos[a]["action_mask"]) for a in env.agents}
    obs, rewards, terminations, truncations, infos = env.step(actions)
```

- Agents: `chef` and `assistant`, each with `Discrete(20)` actions (0 = wait, s+1 = go to station s and interact).
- Observations have the same size for both agents and are built from the agent's own point of view: its own features, then its partner's, then the shared kitchen, then a one-hot agent id. Both agents see the whole kitchen, so one shared network can play both roles.
- `env.state()` returns the global state (the centralized observation), for a centralized critic.
- Both agents receive the same team reward. With the same seed and actions, both interfaces produce exactly the same episode.

```bash
# Generate order CSV files from a config
python scripts/generate_orders.py --config configs/env/medium.yaml --seeds 0 1 2 --out data/orders/medium

# Run one episode with random legal actions and save the logs
python scripts/run_random.py --config configs/env/easy.yaml --out results/logs/random_easy
```

## Results

All methods are evaluated with the same `evaluate()` function on **test seeds 0-19** (the same 20 order streams for every method), using the greedy policy. Each trained method is trained with 3 **train seeds**, and every train seed is evaluated on all 20 test seeds. Values are means ± 95% confidence intervals over all episodes. Every trained method uses 2M environment steps unless noted.

### Medium (open kitchen, main experiment)

| Algorithm | Orders completed | Orders expired | Total reward | Revenue | Avg. tip rate | Handoffs |
|---|---|---|---|---|---|---|
| Random | 0.10 ± 0.13 | 8.85 ± 1.27 | -11.29 ± 1.32 | 2.35 ± 2.55 | 0.9% | 5.10 ± 2.02 |
| Rule-based | 5.10 ± 0.72 | 5.00 ± 1.11 | 10.66 ± 2.41 | 114.93 ± 15.25 | 12.8% | 3.50 ± 0.94 |
| Double DQN (centralized) | 4.83 ± 0.45 | 5.15 ± 0.61 | 9.79 ± 1.36 | 108.51 ± 9.21 | 14.9% | 10.77 ± 0.97 |
| **MaskablePPO (centralized)** | **5.60 ± 0.54** | **4.60 ± 0.61** | **12.78 ± 1.70** | **123.54 ± 10.79** | 14.1% | 11.60 ± 1.12 |
| IPPO | 3.62 ± 0.48 | 6.43 ± 0.58 | 6.61 ± 1.38 | 92.15 ± 10.82 | 19.2% | 18.57 ± 2.05 |
| MAPPO | 3.07 ± 0.45 | 6.83 ± 0.61 | 5.39 ± 1.52 | 88.72 ± 11.77 | 18.9% | 17.57 ± 2.27 |
| IPPO, 5M steps, entropy 0.02 | 3.97 ± 0.62 | 6.00 ± 0.63 | 8.37 ± 1.88 | 102.95 ± 13.28 | 18.2% | 16.70 ± 1.77 |
| MAPPO, 5M steps, entropy 0.02 | 3.15 ± 0.43 | 6.75 ± 0.58 | 6.02 ± 1.39 | 92.19 ± 11.52 | 19.6% | 15.65 ± 1.45 |

### Hard (split kitchen: every handoff goes through a counter; IPPO and MAPPO trained for 3M steps)

| Algorithm | Orders completed | Orders expired | Total reward | Revenue | Avg. tip rate | Handoffs |
|---|---|---|---|---|---|---|
| Random | 0.00 ± 0.00 | 13.90 ± 1.24 | -16.01 ± 1.20 | 0.00 ± 0.00 | 0.0% | 16.25 ± 2.52 |
| Rule-based | 1.40 ± 0.67 | 12.55 ± 1.45 | -6.84 ± 3.04 | 43.56 ± 15.57 | 7.2% | 10.75 ± 2.73 |
| **IPPO** | **2.70 ± 0.34** | **11.82 ± 0.80** | **0.77 ± 1.42** | **82.82 ± 7.44** | 15.7% | 26.08 ± 1.47 |
| MAPPO | 2.22 ± 0.36 | 12.32 ± 0.79 | -3.59 ± 1.58 | 56.32 ± 7.20 | 17.8% | 16.60 ± 1.70 |

Every trained method uses 3 train seeds (60 test episodes); the baselines use the 20 test episodes. The full table (all metrics, all configs) is `results/csv/summary.csv`; the figures are in `results/figs/`.

### Findings

1. **On the split kitchen, learned cooperation clearly beats the hand-written scheduler.** On hard, IPPO completes about twice as many orders as the rule-based policy (2.70 vs 1.40, non-overlapping intervals over 3 train seeds), nearly doubles the revenue and turns a negative total reward positive. When every handoff has to go through a counter, the learned coordination works better than the hand-written one. MAPPO is also ahead of the rule-based policy on average, but its interval overlaps.
2. **More handoffs go with better performance.** On hard, IPPO makes far more handoffs than MAPPO (26.1 vs 16.6) and completes more orders, earns more and has a higher reward.
3. **On the open kitchen, the centralized policy is best.** MaskablePPO completes the most orders on medium (5.60), on par with or slightly above the rule-based policy (5.10, overlapping intervals). The decentralized methods stay well below it (at most 3.97), so on the open kitchen a single policy that controls both agents still has a clear advantage.
4. **IPPO is at least as good as MAPPO in every setting.** On medium, on hard and with longer training, IPPO matches or beats MAPPO: in this task the centralized critic did not help.
5. **The multi-agent policies get stuck in a selective local optimum.** IPPO and MAPPO complete about 3 orders on medium but earn the highest tip rates (about 19% of a possible 20%): they take fewer orders and serve those quickly. Training 2.5x longer with twice the entropy bonus barely changes this (IPPO 3.62 → 3.97, MAPPO 3.07 → 3.15). One of the three IPPO seeds escaped the plateau (5.85 orders, above the rule-based policy); the other two did not, so the outcome depends strongly on the seed.
6. **Training budget matters for the centralized methods.** With 500k steps, MaskablePPO completed 4.60 orders and Double DQN 2.65; with 2M steps they reach 5.60 and 4.83. Policy gradient stays ahead of the value-based method, but most of the earlier gap was undertraining.

**Limitations.** The long runs change two settings at once (5M steps and entropy 0.02), so their effects cannot be separated. Hard was only trained with the multi-agent methods. The centralized methods see the global state; the multi-agent methods share one network and see the whole kitchen, so this is a comparison of training schemes under full observability, not of partial observability. Three train seeds are enough to show the seed sensitivity in finding 5 but not to characterize it.

## Training

All training scripts read their hyperparameters from `configs/algo/`, accept `--timesteps N` to override the training length, validate on **seeds 1000-1004** during training to keep the best checkpoint, and finally evaluate that checkpoint on the **test seeds 0-19** with `evaluate()`. Validation and test seeds never overlap, so the test scores are not biased by checkpoint selection. Models go to `models/{name}_{config}_seed{seed}.*` and results are appended to `results/csv/{name}_{config}.csv` (rows of other train seeds are kept; rerunning a seed replaces its rows).

### Centralized

Both algorithms control the chef and assistant jointly. Their hyperparameters are in `configs/algo/maskppo.yaml` and `configs/algo/ddqn.yaml`.

```bash
python scripts/train_centralized.py --config configs/env/medium.yaml --seed 0 --timesteps 2000000
python scripts/train_ddqn.py        --config configs/env/medium.yaml --seed 0 --timesteps 2000000
```

MaskablePPO logs TensorBoard events and Double DQN writes `curve.csv`, both under `runs/` (ignored by Git).

Double DQN flattens the two actions into `a0 * 20 + a1`, masks illegal pairs, and excludes selecting the same station for both agents. MaskablePPO uses the environment's per-agent masks, so simultaneous station conflicts can still occur.

### Multi-agent (IPPO and MAPPO)

`scripts/train_marl.py` is a single-file PyTorch implementation of both algorithms. The two agents share one actor network (parameter sharing; the agent id in the observation tells it which role it plays), and illegal actions are masked out. The algorithms differ only in the critic:

| | Critic input | Execution |
|---|---|---|
| IPPO | the agent's own observation | decentralized |
| MAPPO | the global state + the agent id | decentralized |

```bash
python scripts/train_marl.py --algo ippo  --config configs/env/medium.yaml --seed 0
python scripts/train_marl.py --algo mappo --config configs/env/hard.yaml   --seed 0 --timesteps 3000000

# a variant with its own name: reads configs/algo/ippo_long.yaml, saves as ippo_long_*
python scripts/train_marl.py --algo ippo --name ippo_long --config configs/env/medium.yaml --seed 0

# evaluate a saved model again without training
python scripts/train_marl.py --algo mappo --config configs/env/medium.yaml --seed 0 --eval-only
```

Hyperparameters are in `configs/algo/ippo.yaml` and `mappo.yaml` (2M steps, 8 parallel environments, 128 steps per rollout, learning rate 3e-4 annealed, γ = 0.99, GAE λ = 0.95, clip 0.2, entropy 0.01, two hidden layers of 256). `ippo_long.yaml` and `mappo_long.yaml` use 5M steps and entropy 0.02. Learning curves go to `results/curves/{name}_{config}_seed{seed}.csv`.

### Running everything in the background

```bash
bash scripts/run_overnight.sh     # centralized seeds 0-2, hard layout, long runs (10 runs)
bash scripts/run_more_seeds.sh    # train seeds 1-2 for the hard and long runs (8 runs)
tail -n 1 runs/*.log              # progress
```

Each run uses one CPU thread (`OMP_NUM_THREADS=1`) and is wrapped in `caffeinate` so a Mac does not sleep; keep the laptop plugged in with the lid open.

## Evaluation and plots

`scripts/evaluate.py` holds the shared evaluation. Every method is evaluated through `evaluate(policy, algo, config, train_seed)`, where `policy(env)` returns `[chef_action, assistant_action]`, so all result files have the same columns: `algo, config, train_seed, eval_seed, total_reward`, every metric of the episode `info`, and per-agent interaction counts (`a0_act_chop`, `a1_act_wash`, ...).

```bash
python scripts/evaluate.py --config medium                                 # random policy, as a check
python scripts/eval_centralized.py --algo maskppo --config medium --seed 0  # re-evaluate a saved centralized model
python scripts/convert_baselines.py      # baselines.py output -> random_{config}.csv / rule_{config}.csv
python scripts/plot_results.py           # figures and summary tables
```

`plot_results.py` reads every `results/csv/{algo}_{config}.csv` and `results/curves/*.csv` and writes:

| Output | Contents |
|---|---|
| `results/figs/performance_{config}.png` | orders completed, orders expired, total reward |
| `results/figs/cooperation_{config}.png` | handoffs, conflicts, idle steps |
| `results/figs/labor_{config}.png` | how often the chef and the assistant did each job (division of labor) |
| `results/figs/learning_{config}.png` | validation learning curves of IPPO / MAPPO |
| `results/csv/summary.csv` | mean, std and 95% CI per algorithm and config |
| `results/csv/summary_{config}.md` | the main metrics as a Markdown table |

## Replay website

Live at **<https://mingyanghan-1021.github.io/DSAN6650-Project-Group03/>**.

`docs/` is a static website (served by GitHub Pages from the `docs/` folder of `main`) that animates recorded episodes: the kitchen from above, the two agents walking between stations, what they hold, what is on the counters and in the cookers (with burn warnings), the open orders, the score and an event log. It has play / pause, step, 1×–8× speed and a time slider, and a table of all replays to switch between policies.

The page cannot run models, so the episodes are exported to JSON first:

```bash
python scripts/export_replays.py --config medium --seed 0 \
    --policies random maskppo ddqn ippo mappo ippo_long mappo_long
python scripts/export_replays.py --config hard --seed 0 --policies random ippo mappo
```

`--seed` picks the order stream (test seed); `--train-seed` picks which saved model to load (default 0). The files go to `docs/replays/` together with `index.json`.

To preview locally (opening `index.html` directly from disk does not work, because the browser blocks loading the JSON files):

```bash
python -m http.server -d docs     # then open http://localhost:8000
```

## Baselines

```bash
# both baselines, 20 seeds x 3 difficulties -> results/csv/
python scripts/baselines.py --policy both --config configs/env/easy.yaml \
    configs/env/medium.yaml configs/env/hard.yaml --seeds 0-19

# one agent only, as a reference for what cooperation adds (open kitchen)
python scripts/baselines.py --policy rule --config configs/env/medium.yaml --seeds 0-19 --solo

# difficulty experiments: parameters are overridden at run time, configs/env stays untouched
python scripts/baselines.py --policy rule --config configs/env/medium.yaml --seeds 0-19 \
    --arrival-scale 0.7 --override burn_after=12

# theoretical capacity of each difficulty (how many dishes 300 steps can serve at best)
python scripts/capacity.py --config configs/env/easy.yaml configs/env/medium.yaml configs/env/hard.yaml
```

Writes one row per episode (`baselines_random.csv`, `baselines_rule.csv`) plus a long-format summary (`baselines_summary.csv`: config / policy / metric / mean / std); `scripts/convert_baselines.py` turns them into the shared format. The rule policy is a recipe scheduler: it turns a dish into a chain of station visits, keeps two dishes in flight, hands the chains out to the two agents, and - when the dish needs no cooker - parks a plate on a counter and carries the components straight onto it. See [docs/baselines.md](docs/baselines.md) for the method, the numbers and the difficulty calibration.

Seeds 0-19:

| | easy | medium | hard |
|---|---|---|---|
| orders completed (random / rule) | 0.00 / 3.65 | 0.10 / 5.10 | 0.00 / 1.40 |
| orders arrived | 7.20 | 13.45 | 18.20 |
| dishes ordered | 8.60 | 17.55 | 29.20 |
| dishes served (rule) | 4.75 | 7.25 | 3.00 |
| revenue (rule) | 70.7 | 114.9 | 43.6 |
| avg tip rate (rule) | 0.174 | 0.128 | 0.072 |
| wasted / burnt (rule) | 0.00 / 0.25 | 0.15 / 0.35 | 2.45 / 0.80 |

The random policy completes about 0 orders everywhere, so the environment is not solvable by chance. `scripts/capacity.py` puts the best possible pace at about 16.9 wall steps per dish (17.8 dishes in 300 steps): easy then demands 47% of that capacity, medium 99% and hard 172%. Medium is therefore designed right at the limit - only a near-optimal policy keeps up - and hard is overloaded on purpose. The rule policy runs at 41 steps per dish (about 2.4x the bound), so it is a lower reference, not an upper bound.

## Project structure

```
restaurant_env/
├── core.py              # simulator core: (state, action) -> new state
├── recipes.py           # loads recipes; checks processing, plating and serving
├── layout.py            # loads the kitchen layout; computes travel times
├── orders.py            # order generation, CSV read/write
├── rewards.py           # events -> reward
├── logger.py            # episode logs (CSV / JSON)
├── centralized_env.py   # Gymnasium interface (centralized version)
└── marl_env.py          # PettingZoo interface (multi-agent version)
data/
├── recipes.json         # recipes
└── layouts/
    ├── open.json        # open kitchen
    └── split.json       # split kitchen
configs/
├── env/                 # easy / medium / hard
└── algo/                # hyperparameters: maskppo, ddqn, ippo, mappo, ippo_long, mappo_long
scripts/
├── baselines.py         # random and rule-based baselines
├── capacity.py          # theoretical capacity of a difficulty
├── convert_baselines.py # baseline CSVs -> shared evaluation format
├── evaluate.py          # shared evaluation (test seeds 0-19)
├── train_centralized.py # MaskablePPO (centralized)
├── train_ddqn.py        # Double DQN (centralized)
├── eval_centralized.py  # re-evaluate saved centralized models
├── train_marl.py        # IPPO and MAPPO (multi-agent)
├── run_overnight.sh     # launch the main background runs
├── run_more_seeds.sh    # extra train seeds for the hard and long runs
├── plot_results.py      # figures and summary tables
├── export_replays.py    # episodes -> JSON for the replay website
├── generate_orders.py   # generate order CSV files
└── run_random.py        # run a random episode and save the logs
tests/                   # environment, multi-agent interface, baselines, training helpers
models/                  # final trained models
results/
├── csv/                 # one file per algorithm and config, plus summaries
├── curves/              # learning curves of the multi-agent runs
└── figs/                # figures
docs/
├── index.html           # replay website
├── replays/             # exported episodes
└── baselines.md         # baseline method and calibration
pytest.ini               # lets pytest import restaurant_env from the project root
```

Rules and data are kept apart: recipes and layouts live in JSON, orders can come from a CSV, and every other parameter is in YAML. `core.py` only advances time.

## Flow

```
order arrives -> take ingredients -> process (chop / fry) -> into pot or oven (cooks on its own)
              -> take a plate and plate the dish -> hand it in at the pass -> tip once the whole order is served
served plates come back dirty to the sink a few steps later -> wash them -> back on the plate rack
```

## Mechanics

**Actions**: each agent picks one action per step. 0 means wait; s+1 means "walk to station s and interact with it". What the interaction does depends on what the agent holds and on the station's state. An action takes travel time + interaction time, and the agent can only choose 0 until it finishes.

**Hands**: an agent holds at most one thing: one food item, or one plate (a plate can hold several items).

**Occupancy**: you cannot choose a station the other agent is walking to or working at. After an action finishes, the agent stays where it is but no longer occupies the station. If both agents choose the same station in the same step, the chef goes first and the assistant's action is dropped for that step (counted as a conflict).

**Movement**: travel time = ⌈Manhattan distance ÷ move speed⌉. On arrival the interaction is checked again; if it no longer applies, the action fails.

**Processing**: the cutting board (chop) and the pan (fry) are active stations; the agent stays there while processing.

**Cookers**: the pot and the oven are passive. Once all inputs are in, they cook on their own and the agent can walk away. If a finished cooker is left too long it **burns**, and someone has to clean it with empty hands.

**Plating**: only items that belong to some dish can go on a plate. Food and a plate can be combined on a counter; with a plate in hand you can also take a bun straight from its bin, or collect the finished dish from a pot or the oven.

**Counters**: each counter holds one thing. Counters are used to prep ahead and to pass things between agents. One agent putting something down and the other picking it up counts as a handoff.

**Orders**: an order has 1–3 dishes and is complete only when all of them are served. It expires at its deadline. Each dish's price is paid as soon as it is served.

**Tips**: when an order is completed, tip = order price × tip rate. The rate is 20% if the order took at most 30 steps, then falls linearly to 0 at 100 steps.

**Plates**: limited in number. A served plate returns to the sink 5 steps later and must be washed before reuse.

**Menu filtering**: the bins only offer ingredients the current menu uses, and the cutting board and pan only perform useful processes.

**Heterogeneity**: the two agents have different skills (see below); a skill set to `null` means that agent cannot do the job. In the split layout each agent can only use the stations in its own zone.

## Actions and observations

There are 19 stations, so each agent has 20 actions and the centralized action space is `MultiDiscrete([20, 20])`. Action k (k ≥ 1) targets station `env.core.layout.names[k-1]`.

| Interaction | Station | Condition |
|---|---|---|
| take ingredient | bin | empty hands |
| ingredient straight onto plate | bin | holding a plate, and the result is a valid partial dish (e.g. the bun for a burger) |
| take plate | plate_rack | empty hands, a clean plate is available |
| pick up / put down | counter | pick up with empty hands, or put down on an empty counter |
| plate | counter | one side is a plate, the other is food, and the result is valid |
| chop / fry | cutting_board / pan | holding a processable item, and the agent has the skill |
| put in | pot / oven | holding food that belongs to one of its recipes |
| collect | pot / oven | finished, holding a plate |
| clean | pot / oven | burnt, empty hands |
| wash plate | sink | empty hands, a dirty plate is waiting, and the agent has the skill |
| throw away | trash | holding food, or holding a non-empty plate (empties it) |
| serve | pass | the plate is exactly a dish that an open order still needs |

The centralized observation is a vector in [0, 1] (300 values for medium) containing:

- each agent's position, target, remaining busy time and item in hand
- the contents of the counters, pots and oven, plus each cooker's status and progress
- the number of plates on the rack, in the sink and on their way back
- the 5 open orders with the earliest deadlines: dishes still needed, time left, time waited
- episode progress and the current order arrival rate

The multi-agent observation (302 values for medium) contains the same information, ordered from the agent's own point of view, plus a one-hot agent id.

## Recipes (data/recipes.json)

| Dish | How to make it | Tools | Price |
|---|---|---|---|
| Salad | chopped lettuce + chopped tomato, plated | cutting board | 10 |
| Tomato Soup | 2 chopped tomatoes in a pot for 6 steps, collected | cutting board, pot | 12 |
| Burger | fried beef + chopped lettuce + bun, plated | pan, cutting board | 16 |
| Tomato Pasta | noodles in a pot for 5 steps + chopped then fried tomato, plated | pot, cutting board, pan | 18 |
| Pizza | dough + chopped tomato + chopped cheese in the oven for 8 steps, collected | cutting board, oven | 20 |

Tomatoes are in almost every dish, so the cutting board is the main shared bottleneck.

## Kitchen layout (data/layouts)

```
y=0  lettuce_bin  tomato_bin  beef_bin   bun_bin    noodle_bin  dough_bin  cheese_bin
y=2  cutting_board            counter_a  counter_b  counter_c              pan
y=4  plate_rack   sink        trash      pass       oven        pot_1      pot_2
     x=0          x=1         x=2        x=3        x=4         x=5        x=6
```

- **open**: both agents can use every station. The chef starts at counter_c and the assistant at counter_a.
- **split**: the chef can only use pan, pot_1, pot_2, oven and pass; the assistant can only use the bins, cutting_board, plate_rack and sink. Both share the three counters and the trash, so every handoff goes through a counter.

## The two agents

| | Move speed (cells/step) | Chop | Fry | Wash |
|---|---|---|---|---|
| chef | 2 | 3 steps | 2 steps | 3 steps |
| assistant | 2 | 2 steps | 4 steps | 2 steps |

## Parameters (medium)

### Episode and data files

| Parameter | Value | Meaning |
|---|---|---|
| episode_length | 300 | steps per episode |
| recipes_file | data/recipes.json | recipes |
| layout_file | data/layouts/open.json | kitchen layout |
| menu | salad, tomato_soup, burger, pasta | dishes in this episode |

### Plates and cookers

| Parameter | Value | Meaning |
|---|---|---|
| n_plates | 6 | total plates |
| initial_dirty_plates | 0 | dirty plates at the start |
| dirty_return_delay | 5 | steps until a served plate reaches the sink |
| burn_after | 8 | steps a finished cooker can wait before burning |
| cooker_clean_time | 2 | steps to clean a burnt cooker |

### Orders (under `orders:`)

| Parameter | Value | Meaning |
|---|---|---|
| orders_file | null | path to an order CSV; null = generate from the seed |
| arrival_rate | 0.03 | constant rate (orders/step), used when arrival_schedule is null |
| arrival_schedule | see below | time-varying rate |
| dishes_per_order_probs | [0.7, 0.3] | probability of 1 / 2 dishes per order |
| dish_weights | null | per-dish weights; null = uniform |
| patience_min / max | 100 / 140 | steps from arrival until an order expires |
| max_visible_orders | 5 | orders shown in the observation |

Arrival rate:

| Step | 0 | 80 | 120 | 200 | 240 | 300 |
|---|---|---|---|---|---|---|
| Rate (orders/step) | 0.02 | 0.03 | 0.07 | 0.07 | 0.03 | 0.02 |

Steps 120–200 are the rush.

### Tips

| Parameter | Value | Meaning |
|---|---|---|
| tip_max_rate | 0.20 | maximum tip rate |
| tip_grace_wait | 30 | full tip if the order takes at most this many steps |
| tip_zero_wait | 100 | no tip at this many steps or more |

### Reward (under `reward:`)

Shared by both agents:

```
reward = 0.1 × (price of served dishes + tips)
       − 1.0 × expired orders − 0.5 × burnt cookers − 0.1 × food items thrown away
       + shaping rewards
```

| Parameter | Value | Meaning |
|---|---|---|
| revenue_scale | 0.1 | revenue-to-reward scale |
| expire_penalty | 1.0 | per expired order |
| burn_penalty | 0.5 | per burnt cooker |
| waste_penalty | 0.1 | per food item thrown away |
| invalid_action_penalty | 0 | chose an action that is not currently allowed |
| failed_action_penalty | 0 | arrived but the interaction no longer applies |
| step_penalty | 0 | per step |
| shaping.enabled | true | turn shaping rewards on or off |
| shaping.chop / fry | 0.05 / 0.05 | per item chopped / fried |
| shaping.cooker_start | 0.1 | a cooker has all its inputs and starts cooking |
| shaping.cooker_collect | 0.1 | finished dish collected from a cooker |
| shaping.plate_add | 0.05 | per item added to a plate |
| shaping.dish_delivered | 0.3 | per dish served |

The waste penalty (0.1) is larger than any single shaping reward (0.05), so a loop of "put it on the plate, then throw it away" has a negative net reward.

In YAML, `orders` and `reward` only need the entries you want to change; the rest use the defaults.

## Difficulty levels

| | easy | medium | hard |
|---|---|---|---|
| Menu | salad, tomato soup, burger | + tomato pasta | + pizza |
| Layout | open | open | split |
| Arrival rate | constant 0.025 | rush 0.07 | rush 0.09 |
| Dishes per order | 1 / 2: 0.8 / 0.2 | 1 / 2: 0.7 / 0.3 | 1 / 2 / 3: 0.5 / 0.35 / 0.15 |
| Order patience | 120–160 | 100–140 | 90–120 |
| Plates | 8 | 6 | 5 (2 dirty at the start) |
| Dishes per episode (approx.) | 9 | 17 | 29 |

According to `scripts/capacity.py`, a near-optimal team needs about 17 steps per dish, so easy is relaxed, medium is right at the limit and hard is overloaded on purpose (see [Baselines](#baselines)).

## Order CSV

```
order_id,arrival_t,deadline_t,dishes
0,26,154,burger
1,70,186,pasta+salad
```

`dishes` are joined with `+`. Set `orders.orders_file` in a config and the environment uses that order stream in every episode.

## Logs

`EpisodeLogger` saves one episode into a folder:

| File | Contents |
|---|---|
| events.csv | one row per event: t, agent, event, station, detail (take, chop, handoff, serve, order completed / expired, burnt, ...) |
| actions.csv | both agents' actions and the reward at every step |
| frames.jsonl | one full state snapshot per step, for replay |
| summary.json | episode summary metrics |

## Evaluation metrics (returned in `info`, cumulative over the episode)

| Metric | Meaning |
|---|---|
| revenue / bill_total / tip_total | total revenue / dish prices / tips |
| avg_tip_rate | average tip rate |
| orders_arrived / completed / expired | orders that arrived / were completed / expired |
| avg_completion_time | average time to complete an order |
| dishes_delivered | dishes served |
| burnt / wasted | burnt cookers / food items thrown away |
| handoffs | handoffs (one agent puts something on a counter, the other picks it up) |
| conflicts | times both agents chose the same station in the same step |
| avg_prepped_on_counter | average number of processed items waiting on counters (prepping ahead) |
| no_clean_plate_steps | steps with no clean plate on the rack |
| avg_open_orders | average number of open orders (backlog) |
| a0_ / a1_ idle / move / work_steps | idle / walking / interacting steps per agent |
| a0_ / a1_ actions | count of each interaction per agent (division of labor) |
| a0_ / a1_ invalid / failed | invalid actions / failed actions per agent |

`info["events"]` holds the event counts for the current step only, which is useful for plotting how things change over time.