#!/bin/bash
# Two-level tracker on 5_1 / 5_2 (cluster >= 300 and >= 1000 px), then fade-900 review videos for all
# two-level runs (highdensity + new movies). Runs 2 trackings / 3 renders at a time to bound memory.
cd ~/research/dicty/experiments/10-two-level-tracker-20261206-0414
PY=../.venv/bin/python
for m in 5_1 5_2; do
  for A in 300 1000; do $PY run_real.py ${m}_timeconvol --min-area $A > logs/real_${m}_A$A.log 2>&1 & done
  wait
done
render () {  # movie run_glob out title
  R=$(ls -d runs/*-$2 | tail -1)
  $PY render_two_level.py $1 $R videos/$3 --fade 900 --title "$4" > logs/render_$3.log 2>&1
}
render timeconvol timeconvol_A300 highdensity_two_level_A300_fade900.mp4 "highdensity | two-level (clusters >= 300 px + cells)" &
render timeconvol timeconvol_A1000 highdensity_two_level_A1000_fade900.mp4 "highdensity | two-level (clusters >= 1000 px + cells)" &
render 5_1_timeconvol 5_1_timeconvol_A300 5_1_two_level_A300_fade900.mp4 "5_1 | two-level (clusters >= 300 px + cells) [not validated on this movie]" &
wait
render 5_1_timeconvol 5_1_timeconvol_A1000 5_1_two_level_A1000_fade900.mp4 "5_1 | two-level (clusters >= 1000 px + cells) [not validated on this movie]" &
render 5_2_timeconvol 5_2_timeconvol_A300 5_2_two_level_A300_fade900.mp4 "5_2 | two-level (clusters >= 300 px + cells) [not validated on this movie]" &
render 5_2_timeconvol 5_2_timeconvol_A1000 5_2_two_level_A1000_fade900.mp4 "5_2 | two-level (clusters >= 1000 px + cells) [not validated on this movie]" &
wait
