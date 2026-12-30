#!/bin/bash
#SBATCH -p all
#SBATCH --gres=gpu:1
#SBATCH --constraint=rtx6000|A6000
#SBATCH --mem=15G
#SBATCH -c 2
#SBATCH -t 00:15:00
#SBATCH -o logs/task_occupancy_%j.log
source benchmarks/cloth_ref/env.sh
datasets=("$@")
if (( ${#datasets[@]} == 0 )); then datasets=(rlbench aloha); fi
for dataset in "${datasets[@]}"; do
  for backend in dense sparse; do
    "$CUDA_HOME/bin/python" -u benchmarks/rlbench_presence/task_clips.py "$backend" always "$dataset"
  done
done
