#!/bin/bash
#SBATCH -p all
#SBATCH --constraint=rtx6000
#SBATCH --gres=gpu:1
#SBATCH -c 2
#SBATCH --mem=20G
#SBATCH -t 10:00:00
#SBATCH -o logs/presence_%A_%a.log
source benchmarks/cloth_ref/env.sh
backends=(dense sparse dense sparse)
conditions=(always always learned learned)
arm=${backends[$SLURM_ARRAY_TASK_ID]}
gate=${conditions[$SLURM_ARRAY_TASK_ID]}
dataset=${1:-rlbench}
out="runs/${dataset}_presence4k/$arm/$gate"
mkdir -p "$out"
exec 9>"$out/.lock"
flock -n 9
"$CUDA_HOME/bin/python" -u benchmarks/rlbench_presence/train.py "$arm" "$gate" "$dataset"
