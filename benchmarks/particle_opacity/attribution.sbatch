#!/bin/bash
#SBATCH -p all
#SBATCH --gres=gpu:1
#SBATCH --constraint=rtx6000|A6000|A5000|rtx3090
#SBATCH --exclude=grogu-1-20
#SBATCH -c 2
#SBATCH --mem=14G
#SBATCH -t 00:20:00
#SBATCH -o logs/opacity_attr_%A_%a.log
# usage: sbatch --array=0-N attribution.sbatch NAME...
source benchmarks/cloth_ref/env.sh
names=("$@")
"$CUDA_HOME/bin/python" -u benchmarks/particle_opacity/attribution.py "${names[$SLURM_ARRAY_TASK_ID]}"
