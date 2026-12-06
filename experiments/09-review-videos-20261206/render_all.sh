#!/bin/bash
# Render the 10 review videos. usage: render_all.sh [FADE]   (FADE=0: full trails -> videos/, FADE>0 -> videos_fade<FADE>/)
cd ~/research/dicty/experiments
FADE=${1:-0}
if [ "$FADE" -gt 0 ]; then V=09-review-videos-20261206/videos_fade$FADE; SUF="_fade$FADE"; EXTRA="--fade $FADE"; else V=09-review-videos-20261206/videos; SUF=""; EXTRA=""; fi
L=09-review-videos-20261206/logs; mkdir -p $V $L
P=".venv/bin/python 09-review-videos-20261206/render_video.py"
R2=02-akt-replica-20261205-1540/runs/20261205-154632-sw_m3
RA=$(ls -d 08-*/runs/*-timeconvol_log_r3_q3+aktgap | tail -1); RB=$(ls -d 08-*/runs/*-timeconvol_hybrid99_log_big1000+aktgap | tail -1)
$P timeconvol _cache/trial_5_spots.parquet _cache/trial_5_edges.parquet $V/highdensity_0_TrackMate_trial5_reference$SUF.mp4 --reversed $EXTRA --title "highdensity | TrackMate trial_5 (Fiji, reference)" > $L/r_tm$SUF.log 2>&1 &
$P timeconvol $R2/spots.parquet $R2/edges.parquet $V/highdensity_1_replica$SUF.mp4 --reversed $EXTRA --title "highdensity | native TrackMate replica" > $L/r_rep$SUF.log 2>&1 &
$P timeconvol $RA/spots.parquet $RA/edges.parquet $V/highdensity_2_trackerA_LoG$SUF.mp4 $EXTRA --title "highdensity | Tracker A: LoG + Kalman (gap closing)" > $L/r_A$SUF.log 2>&1 &
$P timeconvol $RB/spots.parquet $RB/edges.parquet $V/highdensity_3_trackerB_hybrid$SUF.mp4 $EXTRA --title "highdensity | Tracker B: hybrid (clusters + LoG) + Kalman" > $L/r_B$SUF.log 2>&1 &
for m in 5_1 5_2; do
  R=$(ls -d 06-*/runs/*${m}_timeconvol_thr99 | tail -1)
  RA=$(ls -d 08-*/runs/*${m}_timeconvol_log_r3_q3+aktgap | tail -1); RB=$(ls -d 08-*/runs/*${m}_timeconvol_hybrid99_log_big1000+aktgap | tail -1)
  $P ${m}_timeconvol $R/spots.parquet $R/edges.parquet $V/${m}_1_replica$SUF.mp4 --reversed $EXTRA --title "$m | native TrackMate replica" > $L/r_${m}_rep$SUF.log 2>&1 &
  $P ${m}_timeconvol $RA/spots.parquet $RA/edges.parquet $V/${m}_2_trackerA_LoG$SUF.mp4 $EXTRA --title "$m | Tracker A: LoG + Kalman (gap closing) [not validated on this movie]" > $L/r_${m}_A$SUF.log 2>&1 &
  $P ${m}_timeconvol $RB/spots.parquet $RB/edges.parquet $V/${m}_3_trackerB_hybrid$SUF.mp4 $EXTRA --title "$m | Tracker B: hybrid + Kalman [not validated on this movie]" > $L/r_${m}_B$SUF.log 2>&1 &
done
wait
