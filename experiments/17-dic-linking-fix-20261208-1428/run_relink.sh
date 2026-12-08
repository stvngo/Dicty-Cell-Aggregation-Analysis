#!/bin/bash
# Exp 17: re-link the three movies with every linking variant (exp 16 detections), 6 jobs at a time.
cd ~/research/dicty/experiments/17-dic-linking-fix-20261208-1428
PY=../.venv/bin/python
for v in trackmate coast2 coast5 coast2_cap coast5_cap; do
  for m in 5_1_dic 5_2_dic 31_2_dic; do $PY relink_real.py $m $v > logs/relink_${m}_$v.log 2>&1 & done
  wait
done
echo DONE
