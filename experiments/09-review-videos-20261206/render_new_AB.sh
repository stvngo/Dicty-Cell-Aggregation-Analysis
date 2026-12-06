#!/bin/bash
# After the tracker A/B runs on 5_1 / 5_2 finish (exp 08), render their review videos.
cd ~/research/dicty/experiments
while screen -ls | grep -qE "[AB]_5_[12]_timeconvol"; do sleep 20; done
P=".venv/bin/python 09-review-videos-20261206/render_video.py"; V=09-review-videos-20261206/videos; L=09-review-videos-20261206/logs
for m in 5_1 5_2; do
  RA=$(ls -d 08-*/runs/*${m}_timeconvol_log_r3_q3+aktgap | tail -1); RB=$(ls -d 08-*/runs/*${m}_timeconvol_hybrid99_log_big1000+aktgap | tail -1)
  $P ${m}_timeconvol $RA/spots.parquet $RA/edges.parquet $V/${m}_2_trackerA_LoG.mp4 --title "$m | Tracker A: LoG + Kalman (gap closing) [not validated on this movie]" > $L/v_${m}_A.log 2>&1 &
  $P ${m}_timeconvol $RB/spots.parquet $RB/edges.parquet $V/${m}_3_trackerB_hybrid.mp4 --title "$m | Tracker B: hybrid + Kalman [not validated on this movie]" > $L/v_${m}_B.log 2>&1 &
done
wait
