#!/bin/bash
#SBATCH -p all
#SBATCH --gres=gpu:1
#SBATCH --constraint=rtx6000
#SBATCH --exclude=grogu-1-20,grogu-3-20,grogu-2-20,grogu-3-30,grogu-1-15,grogu-2-15,grogu-4-18,grogu-2-5
#SBATCH -c 2
#SBATCH --mem=24G
#SBATCH -t 00:55:00
#SBATCH -o logs/rl_%A_%a.log
# usage: sbatch [--array=0-N] rl.sbatch "SCRIPT.py OPTIONS"...   (one line per task; scripts in this folder)
source benchmarks/cloth_ref/env.sh
runs=("$@")
read -r -a options <<< "${runs[${SLURM_ARRAY_TASK_ID:-0}]}"
"$CUDA_HOME/bin/python" -u benchmarks/particle_opacity/"${options[0]}" "${options[@]:1}"
