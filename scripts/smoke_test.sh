#!/usr/bin/env bash
set -euo pipefail

python3 main.py \
  --dataset Mnist \
  --model mclr \
  --batch_size 20 \
  --learning_rate 0.005 \
  --personal_learning_rate 0.1 \
  --beta 1.0 \
  --lamda 15 \
  --num_global_iters 2 \
  --local_epochs 1 \
  --algorithm FedAvg_Fog \
  --numusers 5 \
  --times 1 \
  --gpu -1

python3 main.py \
  --dataset TrafficSynthetic \
  --model dnn \
  --batch_size 20 \
  --learning_rate 0.005 \
  --personal_learning_rate 0.1 \
  --beta 1.0 \
  --lamda 15 \
  --num_global_iters 2 \
  --local_epochs 1 \
  --algorithm FedAvg_Fog \
  --numusers 5 \
  --times 1 \
  --gpu -1