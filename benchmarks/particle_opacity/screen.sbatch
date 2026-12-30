#!/bin/bash
#SBATCH -p all
#SBATCH --gres=gpu:1
#SBATCH --constraint=A6000|A5000|rtx3090|rtx6000|rtx2080ti
#SBATCH --exclude=grogu-1-20,grogu-3-20,grogu-2-20,grogu-3-30,grogu-1-15,grogu-2-15
#SBATCH -c 2
#SBATCH --mem=20G
#SBATCH -t 00:50:00
#SBATCH -o logs/screen_%A_%a.log
# usage: sbatch --array=0-N screen.sbatch "NAME OPTIONS"...
source benchmarks/cloth_ref/env.sh
runs=("$@")
read -r -a options <<< "${runs[$SLURM_ARRAY_TASK_ID]}"
"$CUDA_HOME/bin/python" -u benchmarks/particle_opacity/screen.py "${options[@]}"
