#!/bin/bash
#SBATCH -p all
#SBATCH --gres=gpu:1
#SBATCH --constraint=rtx6000
#SBATCH -c 2
#SBATCH --mem=20G
#SBATCH -t 00:10:00
#SBATCH -o logs/opacity_checkfast_%A_%a.log
source benchmarks/cloth_ref/env.sh
arms=(dense sparse)
"$CUDA_HOME/bin/python" -u benchmarks/particle_opacity/check_fast.py "${arms[$SLURM_ARRAY_TASK_ID]}"
