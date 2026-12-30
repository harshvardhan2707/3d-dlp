#!/bin/bash
#SBATCH -p all
#SBATCH --constraint=A6000
#SBATCH --exclude=grogu-1-20,grogu-2-5
#SBATCH --gres=gpu:1
#SBATCH -c 3
#SBATCH --mem=20G
#SBATCH -t 00:18:00
#SBATCH -o logs/aloha_speed_%j.log
source benchmarks/cloth_ref/env.sh
for workload in new old; do
  for arm in dense sparse; do
    "$CUDA_HOME/bin/python" -u benchmarks/rlbench_presence/speed_replay.py "$arm" always aloha "$workload"
  done
done
