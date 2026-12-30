#!/bin/bash
#SBATCH -p all
#SBATCH --exclude=grogu-1-20,grogu-3-20,grogu-2-20,grogu-3-30,grogu-1-15,grogu-2-15
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 00:10:00
#SBATCH -o logs/demo_check_%A_%a.log
# usage: sbatch --array=0-N check.sbatch MODEL...
source benchmarks/cloth_ref/env.sh
runs=("$@")
name=${runs[$SLURM_ARRAY_TASK_ID]}
"$CUDA_HOME/bin/python" benchmarks/particle_opacity/demo/pack.py "$name"
node=$(ls /grogu/user/haditya/.vscode-server/cli/servers/*/server/node | head -1)
"$node" benchmarks/particle_opacity/demo/check.js runs/particle_opacity4k/demo/site runs/particle_opacity4k/leak "$name"
which firefox && firefox --version || true
