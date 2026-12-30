#!/bin/bash
#SBATCH -p all
#SBATCH --gres=gpu:1
#SBATCH --constraint=A6000
#SBATCH --exclude=grogu-1-20,grogu-3-20,grogu-2-20,grogu-3-30,grogu-1-15,grogu-2-15
#SBATCH -c 2
#SBATCH --mem=20G
#SBATCH -t 00:12:00
#SBATCH -o logs/speed_%A_%a.log
source benchmarks/cloth_ref/env.sh
work=(train infer)
"$CUDA_HOME/bin/python" -u benchmarks/particle_opacity/speed.py "${work[$SLURM_ARRAY_TASK_ID]}"
