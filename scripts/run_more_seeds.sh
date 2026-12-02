#!/usr/bin/env bash
# Add train seeds 1 and 2 to the hard-layout and long MARL runs (8 runs).
# Run from the project root inside the `kitchen` environment, with the laptop
# plugged in and the lid open:
#   bash scripts/run_more_seeds.sh
#   tail -n 1 runs/*.log                   # check progress
# Results are appended to the existing CSV files next to train seed 0.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs
export OMP_NUM_THREADS=1          # one thread per run, so the runs do not compete for cores

launch() {                        # launch <log name> <command...>
  local log="runs/$1.log"; shift
  caffeinate -i nohup "$@" > "$log" 2>&1 &
  echo "started $log (pid $!)"
}

for seed in 1 2; do
  for algo in ippo mappo; do
    launch "${algo}_hard_${seed}" python scripts/train_marl.py \
      --algo "$algo" --config configs/env/hard.yaml --seed "$seed" --timesteps 3000000
    launch "${algo}_long_medium_${seed}" python scripts/train_marl.py \
      --algo "$algo" --name "${algo}_long" --config configs/env/medium.yaml --seed "$seed"
  done
done
echo "8 runs started. Check progress with: tail -n 1 runs/*.log"