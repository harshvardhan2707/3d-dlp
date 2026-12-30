#!/bin/bash
#SBATCH -p all
#SBATCH --gres=gpu:1
#SBATCH --constraint=rtx2080ti|A6000|A5000|rtx3090|3080ti|rtx6000
#SBATCH --exclude=grogu-1-20,grogu-3-20,grogu-2-20,grogu-3-30,grogu-1-15,grogu-2-15
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 00:20:00
#SBATCH -o logs/opacity_checkport_%j.log
source benchmarks/cloth_ref/env.sh
file=$(mktemp -d)/port.pt
trap 'rm -rf "$(dirname "$file")"' EXIT
"$CUDA_HOME/bin/python" -u benchmarks/particle_opacity/check_port.py tested "$file"
"$CUDA_HOME/bin/python" -u benchmarks/particle_opacity/check_port.py fork "$file"
