#!/bin/bash
# Exp 16 main runs: two-level DIC tracking of 5_1, 5_2, 31_2 (combined rule, floor 0.08), then the floor-0.06 variant.
cd ~/research/dicty/experiments/16-dic-tracking-20261208-0213
PY=../.venv/bin/python
for m in 5_1_dic 5_2_dic 31_2_dic; do $PY run_real.py $m --n-jobs 5 > logs/run_$m.log 2>&1 & done; wait
echo DONE
