"""Linking variants compared in exp 17 (shared by the synthetic and real-movie scripts)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dictytrack.akt import AKTParams
BASE = dict(allow_gap_closing=True, gap_max_distance=5.0, merge_max_distance=3.0, split_max_distance=3.0)
VARIANTS = {
    "trackmate": AKTParams(**BASE),                                              # exp 16: coasting up to 30 frames
    "coast2": AKTParams(**BASE, kalman_max_coast=2),
    "coast5": AKTParams(**BASE, kalman_max_coast=5),
    "coast2_cap": AKTParams(**BASE, kalman_max_coast=2, max_link_disp=4.0, max_link_disp_per_frame=1.0),
    "coast5_cap": AKTParams(**BASE, kalman_max_coast=5, max_link_disp=4.0, max_link_disp_per_frame=1.0),
}
