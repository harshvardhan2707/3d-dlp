#!/bin/bash
#SBATCH -p all
#SBATCH --gres=gpu:1
#SBATCH --constraint=rtx6000|A6000|A5000
#SBATCH -c 2
#SBATCH --mem=14G
#SBATCH -t 00:12:00
#SBATCH -o logs/aloha24_rgb_%j.log
source benchmarks/cloth_ref/env.sh
for backend in dense sparse; do
    "$CUDA_HOME/bin/python" -u benchmarks/rlbench_presence/audit_rgb.py "$backend" always aloha "$@"
done
