#!/bin/bash
# Exp 16 review videos (fade 900), one per movie, from the latest main run of each.
cd ~/research/dicty/experiments/16-dic-tracking-20261208-0213
PY=../.venv/bin/python; mkdir -p videos
for m in 5_1_dic 5_2_dic 31_2_dic; do
  R=$(ls -d runs/*-$m | tail -1)
  $PY render_dic.py $m $R videos/${m}_twolevel_fade900.mp4 --fade 900 --title "$m two-level DIC (exp 16)" > logs/render_$m.log 2>&1 &
done; wait; echo DONE
