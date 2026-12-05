#!/usr/bin/env bash
# Reproduce the PLAID rows of the comparison table: 8 datasets x 3 backbones x 5 seeds, 8-shot.
# Usage: bash scripts/reproduce.sh [data_dir] [run_dir]
set -e
DATA=${1:-data}
RUNS=${2:-runs}
DATASETS="CEDAR GPDS-150 Bengali Hindi GPDS-Synthetic DigitalPersona GreenBit Biometrika"
BACKBONES="resnet18 resnet152 vit_base"
SEEDS="111 222 333 444 555"

for d in $DATASETS; do
  for b in $BACKBONES; do
    for s in $SEEDS; do
      python train.py --data_root "$DATA/$d" --backbone "$b" --shot 8 --seed "$s" \
        --out_dir "$RUNS/${d}_${b}/seed$s"
    done
    python test.py --runs "$RUNS/${d}_${b}"/seed* | tee "$RUNS/${d}_${b}/summary.txt"
  done
done
