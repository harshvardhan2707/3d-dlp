#!/bin/bash
# E: small-object weight 5. F (RLBench): E + the background stays at table level. Two seeds each, then move tests. Only submits.
cd /grogu/user/haditya/SPARSECONV_SPEEDUP_CHECK
B=benchmarks/particle_opacity
C="--gate learned --loss voxel --table --bounded --honest --lift 5"
S="--seed-offset 1000000"
R="--data rlbench --group screen_rl"
train=$(sbatch --parsable --array=0-5 $B/rl.sbatch \
  "screen.py lift $C" "screen.py lift_seed $C $S" \
  "screen.py lift $C $R" "screen.py lift_seed $C $S $R" \
  "screen.py lift_low $C $R --margin 0" "screen.py lift_low_seed $C $S $R --margin 0")
echo "train $train"
export EDIT_CUT=0.25 EDIT_ON=0
echo "move aloha $(sbatch --parsable --dependency=aftercorr:$train --array=0-1 -t 00:20:00 $B/rl.sbatch "edit.py lift" "edit.py lift_seed")"
export EDIT_DATA=rlbench
echo "move rlbench $(sbatch --parsable --dependency=afterok:${train}_2:${train}_3:${train}_4:${train}_5 --array=0-3 -t 00:20:00 $B/rl.sbatch "edit.py lift" "edit.py lift_seed" "edit.py lift_low" "edit.py lift_low_seed")"
unset EDIT_CUT EDIT_ON EDIT_DATA
echo "rescore $(sbatch --parsable --array=0-8 -t 00:15:00 $B/rl.sbatch \
  "screen.py base --rescore" "screen.py base_learned --rescore" "screen.py voxel_learned --rescore" "screen.py voxel_learned_seed --rescore" \
  "screen.py honest --rescore" "screen.py honest_seed --rescore" \
  "screen.py base $R --rescore" "screen.py honest $R --rescore" "screen.py honest_seed $R --rescore")"
