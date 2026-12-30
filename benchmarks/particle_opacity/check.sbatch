#!/bin/bash
#SBATCH -p all
#SBATCH --gres=gpu:1
#SBATCH --constraint=A6000|rtx3090|A5000
#SBATCH --exclude=grogu-1-20
#SBATCH -c 2
#SBATCH --mem=20G
#SBATCH -t 00:15:00
#SBATCH -o logs/opacity_check_%A_%a.log
source benchmarks/cloth_ref/env.sh
checks=(trainer bounded)
"$CUDA_HOME/bin/python" -u benchmarks/particle_opacity/check.py "${checks[$SLURM_ARRAY_TASK_ID]}"
