#!/usr/bin/env bash
set -euo pipefail

COMMON_ARGS=(
  --dataset Mnist
  --model mclr
  --batch_size 20
  --learning_rate 0.005
  --lamda 15
  --num_global_iters 800
  --local_epochs 1
  --numusers 5
  --times 2
)

python3 main.py "${COMMON_ARGS[@]}" --algorithm FedAvg --beta 1.0 --gpu 0
python3 main.py "${COMMON_ARGS[@]}" --algorithm FedAvg_Fog --beta 1.0 --gpu 0
python3 main.py "${COMMON_ARGS[@]}" --algorithm PerAvg --beta 0.001 --gpu 0
python3 main.py "${COMMON_ARGS[@]}" --algorithm PerAvg_Fog --beta 0.001 --gpu 0
python3 main.py "${COMMON_ARGS[@]}" --algorithm pFedMe --beta 1.0 --K 5 --personal_learning_rate 0.1 --gpu 0