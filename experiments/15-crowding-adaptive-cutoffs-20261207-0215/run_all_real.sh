#!/bin/bash
# Crowding-adaptive rule (rho 3 and 4, strict-crowd) on all four movies, each followed by exp 12's DIC check.
cd ~/research/dicty/experiments/15-crowding-adaptive-cutoffs-20261207-0215
PY=../.venv/bin/python
for rho in 3 4; do
  for pair in "timeconvol 5_1_timeconvol" "5_2_timeconvol 31_2_timeconvol"; do
    for m in $pair; do $PY run_real.py $m --rho $rho --n-jobs 8 > logs/real_${m}_rho${rho}.log 2>&1 & done; wait
  done
done
echo DONE
