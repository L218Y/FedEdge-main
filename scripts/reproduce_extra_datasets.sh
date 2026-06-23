#!/usr/bin/env bash
set -euo pipefail

OMNIGLOT_ARGS=(
  --dataset Omniglot
  --model cnn
  --batch_size 20
  --learning_rate 0.005
  --lamda 15
  --num_global_iters 400
  --local_epochs 1
  --numusers 5
  --times 2
)

METRLA_ARGS=(
  --dataset METRLA
  --model dnn
  --batch_size 20
  --learning_rate 0.005
  --lamda 15
  --num_global_iters 400
  --local_epochs 1
  --numusers 5
  --times 2
)

TRAFFIC_SYNTHETIC_ARGS=(
  --dataset TrafficSynthetic
  --model dnn
  --batch_size 20
  --learning_rate 0.005
  --lamda 15
  --num_global_iters 100
  --local_epochs 1
  --numusers 5
  --times 1
)

python3 main.py "${OMNIGLOT_ARGS[@]}" --algorithm FedAvg --beta 1.0 --gpu 0
python3 main.py "${OMNIGLOT_ARGS[@]}" --algorithm FedAvg_Fog --beta 1.0 --gpu 0
python3 main.py "${OMNIGLOT_ARGS[@]}" --algorithm PerAvg --beta 0.001 --gpu 0
python3 main.py "${OMNIGLOT_ARGS[@]}" --algorithm PerAvg_Fog --beta 0.001 --gpu 0

python3 main.py "${METRLA_ARGS[@]}" --algorithm FedAvg --beta 1.0 --gpu 0
python3 main.py "${METRLA_ARGS[@]}" --algorithm FedAvg_Fog --beta 1.0 --gpu 0
python3 main.py "${METRLA_ARGS[@]}" --algorithm PerAvg --beta 0.001 --gpu 0
python3 main.py "${METRLA_ARGS[@]}" --algorithm PerAvg_Fog --beta 0.001 --gpu 0

python3 main.py "${TRAFFIC_SYNTHETIC_ARGS[@]}" --algorithm FedAvg_Fog --beta 1.0 --gpu 0