# Tracking experiments

The goal is a **native (Python) tracker that reproduces, then beats, the TrackMate Advanced Kalman Tracker (AKT)
pipeline** behind trial_5. It is then applied to the new movies (5_1, 5_2 and, since 2026-12-06, 31_2). The reference is the trial_5 TrackMate
output, which is good but **not ground truth**. "Beats" is therefore judged with evidence that doesn't depend on it
(see the experiments below).

## Where things live
* **Compute and data:** `rappel:~/research/dicty` (this clone, branch `experiments/tracking`). Nothing large goes on the laptop.
* **Code:** `experiments/dictytrack/`, a shared package.
  * `io.py`: loading.
  * `trackmate_detector.py`: exact TrackMate detector.
  * `akt.py`: AKT port.
  * `metrics.py`: comparison against a reference graph.
  * `viz.py`: screenshots.
  * `run.py`: run directories and provenance.
* **Environment:** `uv` (`experiments/pyproject.toml` + `uv.lock`, Python 3.12). Run `cd experiments && uv sync`.
  Tests: `uv run pytest`.
* **Data and outputs:** DVC.
  * `data/raw.dvc` (movies) and `results/trial_5.dvc` (TrackMate CSVs).
  * `experiments/<exp>/runs.dvc` for each experiment's outputs.
  * Remote `rappel-store` = `rappel:~/research/dicty-dvc-store`.
  * Raw movies and CSVs are mirrored to a private Hugging Face dataset (see below).
* **Every experiment** has its own folder `NN-name-YYYYMMDD-HHMM/` containing:
  * a `README.md`: goal, what was done, what worked and what didn't, results;
  * its scripts;
  * `runs/<timestamp>-<tag>/` with `summary.json` (provenance: git commit, args, host), logs, parquet outputs and screenshots.

## Index
| # | experiment | status | headline |
|---|---|---|---|
| 01 | [TrackMate threshold-detector replica](01-trackmate-detector-replica-20261205-1515/README.md) | done | 557,430 / 557,431 reference spots reproduced exactly (46 s for 4000 frames) |
| 02 | [Advanced Kalman Tracker replica](02-akt-replica-20261205-1540/README.md) | done | edge recall 99.994%, precision 99.996%, splits 3/3, tracklet IDF1 0.9965; inferred settings: gap closing off, merge/split 3 px |
| 03 | [synthetic benchmark with known truth](03-synthetic-benchmark-20261205-1552/README.md) | done | simulator calibrated to the real movie; the "time convolution" is a 5×5 max filter plus a 51-frame box (fit on 5_1, r = 0.976) |
| 04 | [alternative linkers on identical detections](04-alt-linkers-20261205-1600/README.md) | partial | all linkers agree with TM on ≥ 98% of (mostly trivial) links; ranking needs ground truth |
| 05 | [detector alternatives](05-detectors-20261205-1610/README.md) | partial | threshold 99 misses dim cells and merges clusters; time convolution smears motion; c1 resolves single cells |
| 06 | [new movies, TrackMate-equivalent](06-new-movies-trackmate-equivalent-20261205-1620/README.md) | done | 5_1, 5_2 and 31_2 tracked (≈ 2–3.5 min each); 5_2 late frames need a normalized threshold; 31_2 has 2964 frames |
| 07 | [candidates scored against ground truth](07-candidates-on-synthetic-20261205-1840/README.md) | done | **LoG + AKT beats TrackMate on single cells**: IDF1 0.67 vs 0.28, switches 0.40 vs 1.27, velocity error 0.030 vs 0.071; hybrid B adds coverage in clusters |
| 08 | [recommended trackers on the real movie](08-best-on-real-20261205-1910/README.md) | done | 6× more cells tracked with similar track lengths; same chemotaxis signal (frames 750–1600), far less noisy; also run on 5_1, 5_2 and 31_2 (unvalidated; 31_2's bright background lets LoG pick up texture) |
| 09 | [review videos](09-review-videos-20261206/README.md) | done | every tracker over every frame of every movie: 13 full-trail and 13 fading-trail (900 frames) videos |
| 10 | [two-level tracker](10-two-level-tracker-20261206-0414/README.md) | done | clusters are single TrackMate-identical contour objects, cells are tracked outside them, with explicit JOIN/LEAVE events (89–93% confirmed on synthetic data); fewest identity switches of all trackers; run on Capture 4, 5_1, 5_2 and 31_2 |
| 11 | [background-relative detection](11-background-relative-detection-20261207-0018/README.md) | done | relative cutoffs AND the floor of 40 fix raised/drifting backgrounds: DIC support reaches the replica on 5_2 (42%) and 31_2 (57%) with 31–40% fewer spots, equal to Tracker A elsewhere; costs dim cells in the dense carpet; late 5_2 unsolved |
| 12 | [track filters + DIC/brightfield check](12-track-filters-dic-20261207-0040/README.md) | done | DIC and c1 give an independent real-data test (replica ceiling ~55–60%); flicker and weak tracks are noise; stationary tracks are half real (flag, don't delete); duration/quality filters are cheap but not the fix |
| 13 | [temporal background](13-temporal-background-20261207-0200/README.md) | done | detecting on image − 75-min median removes static texture (synthetic precision 0.95) but loses ~half the cells; as a veto it raises DIC support only by dropping cells; use only on texture-dominated segments (5_2 after ~2400) |
| 14 | [brightfield (DIC) detection](14-brightfield-detection-20261207-0225/README.md) | done | DIC detector + AKT on 5_1/5_2/31_2: 75–90% of fluorescence spots sit on a DIC object (25% in late 5_2, confirming texture there); sees the late-5_2 cells; DIC speeds 2–4× fluorescence: the time convolution damps kinematics; Capture 4's c1 unusable |
| 15 | [crowding-adaptive cutoffs](15-crowding-adaptive-cutoffs-20261207-0215/README.md) | done | synthetic: ρ=3 recovers ~80% of the strict rule's lost recall; real: added spots only ~half as DIC-supported as strict ones, and in late 5_2 the rule re-admits texture (support 42% → 34%); not adopted as default |
| 16 | [two-level tracking on DIC](16-dic-tracking-20261208-0213/README.md) | done (labels pending) | 5_1/5_2/31_2 tracked on the brightfield channel: dimming is a harmless gain change; dish-edge + 31_2 organism masked; crowding-proof detector triples dense-carpet detections in 5_2; second-half tracks look like clean particle motion (user review); open: early under-detection (5_1/5_2), long Kalman-coasting links, labels |
| 17 | [linking fix + early-contrast check](17-dic-linking-fix-20261208-1428/README.md) | done | long straight links came from Kalman coasting (up to 30 frames): limiting coasting to 5 frames + a displacement cap removes all links > 10 px (6-15 k per movie before) at a cost of 4-6 points of long-tracklet coverage; synthetic identity accuracy kept. Early under-detection in 5_1/5_2 is mainly brightness-driven contrast compression above ~35-40 k counts (31_2 never that bright) |
| 18 | [cAMP readout per tracked cell](18-dic-fluorescence-readout-20261208-1450/README.md) | done | raw fluorescence and DIC registered (zero shift, zero lag); disc readout at every DIC cell (S/noise 14-22); 97% of long tracklets oscillate with a 6.5-7.75 min period, the population oscillates in sync and dark cells form travelling bands; binary dark calls have a 13-24% background -> use continuous signal / phase |
| 19 | [local cAMP-wave phase field](19-wave-phase-field-20261210-0458/README.md) | done | Hilbert phase per 8 px patch from fluorescence over DIC-occupied pixels only; speed/direction confirmed by cross-correlation (ratio 0.88-0.93, direction cos 0.94-0.98 after noise correction) and per-cell phases (median 15-21 deg); waves ~320-330 um/min early, slowing to ~140-175; period 5.5-7.3 min; coherent (no singularities) until ~frame 1500-2000, then breaking into target waves / fragments around aggregates (**see exp 21: late fragments and late speeds were noise-level; use V2 validity**) |
| 20 | [cell motion vs wave phase](20-motion-vs-wave-phase-20261210-0516/README.md) | done | chemotaxis toward the local wave source peaks on the rising cAMP phase (cos ~0.2, 1.5-1.6x random, speed +12-19%) and does not reverse behind the wave; wave guidance first, density pull later; boundary question open: DIC detectability itself oscillates with phase |
| 21 | [phase quality control](21-phase-qc-20261219-0336/README.md) | done | exp 19's validity was too loose (noise amplitude 0.13-0.18 vs cutoff 0.05): stricter V2 (amplitude > noise AND neighbours agree) gives ~1% valid before waves (= null), 73-91% during the coherent period; no circularity (leave-one-out ring phase gives the same curve); shuffled-phase null is flat; chemotaxis peak 0.26-0.31 (95% block-bootstrap CI) at -45 to -75 deg, robust to settings; 31_2 shows a weak reversal behind the wave; exp 19's late fragments/speeds were noise-level |
| 22 | [does signalling attract?](22-signalling-attraction-20261219-0438/README.md) | done | mentor's stop test not possible (1-6 cluster stop events, 0-2 with controls); single cells: no detectable individual attraction (< ~0.01-0.02 um/min); 31_2: inflow toward oscillating clusters is locked to the cluster's own cAMP cycle (depth 0.21-0.26 vs control 0.05-0.08; absent while quiet) and waves propagate outward from them (sources); 5_1 suggestive, 5_2 not; average inward drift persists when quiet |
| 23 | [relay, refractoriness, pacemakers](23-relay-pacemakers-20261219-0506/README.md) | done | cells relay the wave (lag linear in distance along the wave; cell-level speed 344-448 um/min vs field 290-360; control flat); refractory period ~5 min (robust to a wider filter band); early waves come from outside the view and do not mark future aggregates, but once aggregates form they become wave sources; individual cells keep small consistent timing offsets (~+-20 s) of unknown origin; the phase-leader map was noise |
| 24 | [the boundary question](24-boundary-question-20261219-0528/README.md) | done | in fluorescence, cluster arms go dark at the cluster's cAMP peak (bright fraction -1.5 to -5.6 points, fragments +0.25; individual clusters 0.97 -> 0.81, 1 -> 3 pieces) while the DIC cluster stays one object: the wave's 'separation' is optical; physically, neighbours along the wave stretch on the rising phase and compress just before the peak (+-0.1 um/min density wave, control flat) with no lasting gaps; cluster-gap breathing inconclusive |
| 25 | [why the wave breaks up](25-wave-breakup-20261219-1441/README.md) | done | dedicated singularity detection (amplitude-valid, smoothed; plaquette and 5x5-loop winding, tracked, vs shifted null): the real field has almost no break points (66-223 per movie, 2-5 persistent, vs 6k-128k in the null); they appear only late as gaps open and sit at low density (9th-27th percentile); the wave does not shatter into spirals but shrinks into islands around streams/aggregates as aggregation removes the cells that relay it |
| A1 | [Capture 4 tracker comparison](analysis/capture4-tracker-comparison-20261207-0020/README.md) | done | all trackers show the same chemotactic episode (frames ~750–1600), no early −1 bias; cells peak at ~1000, clusters later and stronger; MSD, NN distance, speeds compared |

## Conventions
* Frames: `trial_5` CSVs and every replica output use **TrackMate's frame numbering on the time-reversed stack**
  (movie frame = 3999 − FRAME). `load_reference(time="forward", n_frames=4000)` converts to real time, swapping
  source and target.
* Coordinates are pixels, with x to the right and y down. Pixel centres are at integers (TrackMate convention).

## Hugging Face
A private dataset (raw TIFFs plus TrackMate CSVs) is uploaded with `experiments/scripts/hf_upload.py` once
`hf auth login` has been run on rappel.
