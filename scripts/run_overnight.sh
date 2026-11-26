#!/usr/bin/env bash
# Launch every overnight training run in the background (run from the project root,
# inside the `kitchen` conda environment, with the laptop plugged in and the lid open).
#
#   bash scripts/run_overnight.sh          # start all 10 runs
#   tail -n 1 runs/*.log                   # check progress
#
# 1. Centralized MaskablePPO and Double DQN on medium: seeds 0-2, 2M steps
#    (same training budget as IPPO/MAPPO; replaces the earlier 500k-step seed-0 runs)
# 2. IPPO and MAPPO on hard (split kitchen, every handoff through a counter): seed 0, 3M steps
# 3. Longer IPPO and MAPPO on medium: seed 0, 5M steps, entropy 0.02 (configs/algo/*_long.yaml)
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs
export OMP_NUM_THREADS=1          # one thread per run, so the runs do not compete for cores

launch() {                        # launch <log name> <command...>
  local log="runs/$1.log"; shift
  caffeinate -i nohup "$@" > "$log" 2>&1 &
  echo "started $log (pid $!)"
}

for seed in 0 1 2; do
  launch "maskppo_medium_${seed}" python scripts/train_centralized.py \
    --config configs/env/medium.yaml --seed "$seed" --timesteps 2000000
  launch "ddqn_medium_${seed}" python scripts/train_ddqn.py \
    --config configs/env/medium.yaml --seed "$seed" --timesteps 2000000
done

for algo in ippo mappo; do
  launch "${algo}_hard_0" python scripts/train_marl.py \
    --algo "$algo" --config configs/env/hard.yaml --seed 0 --timesteps 3000000
  launch "${algo}_long_medium_0" python scripts/train_marl.py \
    --algo "$algo" --name "${algo}_long" --config configs/env/medium.yaml --seed 0
done

echo "10 runs started. Check progress with: tail -n 1 runs/*.log"