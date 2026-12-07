#!/bin/bash
# DIC/brightfield support of Tracker A (absolute LoG, exp 08) and the replica (exp 06/02) on every movie.
cd ~/research/dicty/experiments/12-track-filters-dic-20261207-0040
PY=../.venv/bin/python
for m in 5_1 5_2; do
  RA=$(ls -d ../08-*/runs/*-${m}_timeconvol_log_r3_q3+aktgap | tail -1); RR=$(ls -d ../06-*/runs/*-${m}_timeconvol_thr99 | tail -1)
  $PY run_dic_check.py ${m}_timeconvol trackerA_abs $RA/spots.parquet $RA/edges.parquet > logs/${m}_trackerA_abs.log 2>&1
  $PY run_dic_check.py ${m}_timeconvol replica $RR/spots.parquet $RR/edges.parquet --reversed > logs/${m}_replica.log 2>&1
done
RA=$(ls -d ../08-*/runs/*-timeconvol_log_r3_q3+aktgap | grep -v _timeconvol_ | tail -1)
$PY run_dic_check.py timeconvol trackerA_abs $RA/spots.parquet $RA/edges.parquet > logs/highdensity_trackerA_abs.log 2>&1
$PY run_dic_check.py timeconvol replica ../02-akt-replica-20261205-1540/runs/20261205-154632-sw_m3/spots.parquet ../02-akt-replica-20261205-1540/runs/20261205-154632-sw_m3/edges.parquet --reversed > logs/highdensity_replica.log 2>&1
echo DONE
