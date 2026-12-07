#!/bin/bash
# Run every tracker on movie 31_2 (time-convolved, added 2026-12-06) and render its review videos.
# Trackings: exp 06 TrackMate-equivalent replica, exp 08 trackers A (LoG) and B (hybrid),
# exp 10 two-level tracker (clusters >= 300 and >= 1000 px). Videos: exp 09 style (full + fade900)
# for replica / A / B, exp 10 two-level fade900. Logs go to each experiment's logs/ folder.
set -u
cd ~/research/dicty/experiments
PY=$PWD/.venv/bin/python
M=31_2_timeconvol
E6=06-new-movies-trackmate-equivalent-20261205-1620
E8=08-best-on-real-20261205-1910
E9=09-review-videos-20261206
E10=10-two-level-tracker-20261206-0414

# 1) trackings: replica + A + B together, then the two two-level runs
$PY $E6/run_movie.py $M > $E6/logs/$M.log 2>&1 &
$PY $E8/run_real.py --movie $M --no-ref --detector log_r3_q3 --linker aktgap > $E8/logs/${M}_A.log 2>&1 &
$PY $E8/run_real.py --movie $M --no-ref --detector hybrid99_log_big1000 --linker aktgap > $E8/logs/${M}_B.log 2>&1 &
wait
(cd $E10 && $PY run_real.py $M --min-area 300 > logs/real_31_2_A300.log 2>&1) &
(cd $E10 && $PY run_real.py $M --min-area 1000 > logs/real_31_2_A1000.log 2>&1) &
wait

# 2) review videos
R6=$(ls -d $E6/runs/*-${M}_thr99 | tail -1)
RA=$(ls -d $E8/runs/*-${M}_log_r3_q3+aktgap | tail -1)
RB=$(ls -d $E8/runs/*-${M}_hybrid99_log_big1000+aktgap | tail -1)
V=$E9/render_video.py
NV="[not validated on this movie]"
for FADE in 0 900; do
  if [ $FADE -gt 0 ]; then OUT=$E9/videos_fade900; SUF=_fade900; EX="--fade 900"; else OUT=$E9/videos; SUF=""; EX=""; fi
  $PY $V $M $R6/spots.parquet $R6/edges.parquet $OUT/31_2_1_replica$SUF.mp4 --reversed $EX --title "31_2 | native TrackMate replica" > $E9/logs/r_31_2_rep$SUF.log 2>&1 &
  $PY $V $M $RA/spots.parquet $RA/edges.parquet $OUT/31_2_2_trackerA_LoG$SUF.mp4 $EX --title "31_2 | Tracker A: LoG + Kalman (gap closing) $NV" > $E9/logs/r_31_2_A$SUF.log 2>&1 &
  $PY $V $M $RB/spots.parquet $RB/edges.parquet $OUT/31_2_3_trackerB_hybrid$SUF.mp4 $EX --title "31_2 | Tracker B: hybrid + Kalman $NV" > $E9/logs/r_31_2_B$SUF.log 2>&1 &
  wait
done
for A in 300 1000; do
  R=$(ls -d $E10/runs/*-${M}_A$A | tail -1)
  (cd $E10 && $PY render_two_level.py $M ../$R videos/31_2_two_level_A${A}_fade900.mp4 --fade 900 \
     --title "31_2 | two-level (clusters >= $A px + cells) $NV" > logs/render_31_2_two_level_A${A}_fade900.mp4.log 2>&1) &
done
wait
echo ALL_DONE
