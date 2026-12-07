#!/bin/bash
# Combined rule (relative k_snr 1.5 / k_contrast 1 AND absolute floor 40) on all four movies, then the exp 12 DIC check.
cd ~/research/dicty/experiments/11-background-relative-detection-20261207-0018
PY=../.venv/bin/python
for pair in "timeconvol 5_1_timeconvol" "5_2_timeconvol 31_2_timeconvol"; do
  for m in $pair; do $PY run_real.py $m --k-snr 1.5 --k-contrast 1 --abs-floor 40 > logs/real_${m}_snr1.5_c1_floor40.log 2>&1 & done; wait
done
cd ../12-track-filters-dic-20261207-0040
for R in ../11-*/runs/*-real-*_floor40; do
  m=$(basename $R | sed -E "s/^[0-9-]+real-(.*)-snr.*/\1/")
  $PY run_dic_check.py $m A_rel_snr1.5_c1_floor40 $R/A_rel/spots.parquet $R/A_rel/edges.parquet > logs/${m}_A_rel_snr1.5_c1_floor40.log 2>&1
done
echo DONE
