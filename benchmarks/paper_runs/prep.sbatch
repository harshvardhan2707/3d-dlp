#!/bin/bash
#SBATCH -p all
#SBATCH -c 1
#SBATCH --mem=12G
#SBATCH -t 00:30:00
#SBATCH --exclude=grogu-1-20,grogu-3-20,grogu-2-20,grogu-3-30,grogu-1-15,grogu-2-15,grogu-4-18,grogu-2-5
#SBATCH -o logs/paper_prep_%j.log
source benchmarks/cloth_ref/env.sh
"$CUDA_HOME/bin/python" -u benchmarks/paper_runs/prep.py "$@"
