#!/bin/bash
# Exp 17 review videos: the chosen linking (coast5_cap) on exp 16's detections, rendered with exp 16's render_dic.py (unmodified).
cd ~/research/dicty/experiments/17-dic-linking-fix-20261208-1428
PY=../.venv/bin/python; mkdir -p videos
for m in 5_1_dic 5_2_dic 31_2_dic; do
  R=$(ls -d runs/*-$m-coast5_cap | tail -1)
  $PY ../16-dic-tracking-20261208-0213/render_dic.py $m $R videos/${m}_coast5cap_fade900.mp4 --fade 900 --title "$m DIC, linking fix (exp 17)" > logs/render_$m.log 2>&1 &
done; wait; echo DONE
