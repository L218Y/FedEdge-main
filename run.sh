#!/bin/bash
#SBATCH -N 1
#SBATCH --partition=batch
#SBATCH --array=1-1
#SBATCH -J pFedMe
#SBATCH -o pFedMe.%J.out
#SBATCH -e pFedMe.%J.err
#SBATCH --mail-user=liang.zhang@kaust.edu.sa
#SBATCH --mail-type=ALL
#SBATCH --time=1:00:00
#SBATCH --mem=64G
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1


python3 main.py --dataset Mnist --model mclr --batch_size 20 --learning_rate 0.005 --personal_learning_rate 0.1 --beta 1 --lamda 15 --num_global_iters 800 --local_epochs 1 --algorithm pFedMe --numusers 5 --times 2
#python3 main.py --dataset Mnist --model mclr --batch_size 20 --learning_rate 0.005 --num_global_iters 800 --local_epochs 1 --algorithm FedAvg --numusers 5  --times 2
#python3 main.py --dataset Mnist --model mclr --batch_size 20 --learning_rate 0.005 --beta 0.001  --num_global_iters 800 --local_epochs 1 --algorithm PerAvg --numusers 5  --times 2
#python3 main.py --dataset Mnist --model mclr --batch_size 20 --learning_rate 0.005 --beta 0.001  --num_global_iters 800 --local_epochs 1 --algorithm PerAvg_Fog --numusers 5  --times 2



#python3 main.py --dataset Mnist --model mclr --batch_size 20 --learning_rate 0.005 --num_global_iters 800 --local_epochs 1 --algorithm FedAvg_Fog --numusers 5  --times 2