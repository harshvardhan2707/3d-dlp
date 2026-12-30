#!/bin/bash
#SBATCH -p all
#SBATCH -c 1
#SBATCH --mem=4G
#SBATCH -t 00:30:00
#SBATCH --exclude=grogu-1-20,grogu-3-20,grogu-2-20,grogu-3-30,grogu-1-15,grogu-2-15,grogu-4-18,grogu-2-5
#SBATCH -o logs/stack_download_%j.log
# MimicGen Stack D0, public dataset, checked against its published SHA-256.
set -euo pipefail
cd /grogu/user/haditya/SPARSECONV_SPEEDUP_CHECK
[[ $(hostname -s) != grogu ]]
mkdir -p data/mimicgen_stack
cd data/mimicgen_stack
if [[ ! -f stack_d0.hdf5 ]]; then
  curl -fL --retry 3 -o stack_d0.part https://huggingface.co/datasets/amandlek/mimicgen_datasets/resolve/main/core/stack_d0.hdf5
  echo "3b687047f9d6446da762c9afe4fcb87d77a1a7c2ddf7527c56965311777868f3  stack_d0.part" | sha256sum -c
  mv stack_d0.part stack_d0.hdf5
fi
ls -l
