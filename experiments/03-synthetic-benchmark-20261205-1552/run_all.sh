#!/bin/bash
# Final benchmark: generate the two scenario movies, calibration evidence, baselines.
set -e
cd "$(dirname "$0")"
PY=../.venv/bin/python
$PY generate.py --preset full --seed 0 --tag bench_full_s0
$PY generate.py --preset early --seed 0 --tag bench_early_s0
FULL=$(ls -d runs/*-bench_full_s0 | tail -1); EARLY=$(ls -d runs/*-bench_early_s0 | tail -1)
$PY compare_real.py $FULL
$PY compare_real.py $EARLY
$PY baselines.py $FULL $EARLY --thresholds 60 80 99 --reverse99
