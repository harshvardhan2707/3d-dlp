#!/bin/bash
# Short checks of the small-object loss (E), the lower background limit (F), re-scoring and tracking. Run on the head node: it only submits.
cd /grogu/user/haditya/SPARSECONV_SPEEDUP_CHECK
B=benchmarks/particle_opacity
C="--gate learned --loss voxel --table --bounded --honest"
sbatch --parsable --array=0-5 -t 00:20:00 $B/rl.sbatch \
  "decomposition.py" \
  "screen.py e_rl $C --lift 5 --data rlbench --group lift_smoke --updates 100" \
  "screen.py f_rl $C --lift 5 --margin 0 --data rlbench --group lift_smoke --updates 100" \
  "screen.py e $C --lift 5 --group lift_smoke --updates 100" \
  "screen.py honest --data rlbench --group screen_rl --rescore" \
  "stability.py honest 0 3"
