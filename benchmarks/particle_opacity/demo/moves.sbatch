#!/bin/bash
#SBATCH -p all
#SBATCH --exclude=grogu-1-20,grogu-3-20,grogu-2-20,grogu-3-30,grogu-1-15,grogu-2-15
#SBATCH -c 1
#SBATCH --mem=6G
#SBATCH -t 00:05:00
#SBATCH -o logs/demo_moves_%j.log
source benchmarks/cloth_ref/env.sh
$(ls /grogu/user/haditya/.vscode-server/cli/servers/*/server/node | head -1) benchmarks/particle_opacity/demo/moves.js runs/particle_opacity4k/demo/site "$@"
