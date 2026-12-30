#!/bin/bash
#SBATCH -p all
#SBATCH --gres=gpu:1
#SBATCH --exclude=grogu-1-20
#SBATCH -c 2
#SBATCH --mem=20G
#SBATCH -t 00:15:00
#SBATCH -o logs/opacity_timing_%A_%a.log
# usage: sbatch --array=0-N --constraint=GPU timing.sbatch train|infer MODE...
source benchmarks/cloth_ref/env.sh
work=$1; shift
modes=("$@")
read -r -a mode <<< "${modes[$SLURM_ARRAY_TASK_ID]}"  # "MODE" or "MODE REPLACEMENTS"
for arm in dense sparse; do
    "$CUDA_HOME/bin/python" -u benchmarks/particle_opacity/timing.py "$arm" "$work" "${mode[@]}"
done
