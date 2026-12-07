#!/bin/bash
# Relative detectors on all four real movies at two settings, then the exp 12 DIC/brightfield check of each A_rel run.
cd ~/research/dicty/experiments/11-background-relative-detection-20261207-0018
PY=../.venv/bin/python
for S in "1 0.5" "1.5 1"; do set -- $S
  for pair in "timeconvol 5_1_timeconvol" "5_2_timeconvol 31_2_timeconvol"; do
    for m in $pair; do $PY run_real.py $m --k-snr $1 --k-contrast $2 > logs/real_${m}_snr$1_c$2.log 2>&1 & done; wait
  done
done
cd ../12-track-filters-dic-20261207-0040
for R in ../11-*/runs/*-real-*; do
  m=$(basename $R | sed -E "s/^[0-9-]+real-(.*)-snr.*/\1/"); s=$(basename $R | sed -E "s/.*-(snr[^/]*)$/\1/")
  $PY run_dic_check.py $m A_rel_$s $R/A_rel/spots.parquet $R/A_rel/edges.parquet > logs/${m}_A_rel_$s.log 2>&1
done
echo DONE
