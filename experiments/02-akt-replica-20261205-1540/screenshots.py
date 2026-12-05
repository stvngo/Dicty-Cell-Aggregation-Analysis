"""Visual comparison of the native AKT replica with TrackMate (trial_5).

Writes to <run>/screens/:
  full_f<frame>.png        whole frame, cyan circles = TrackMate spots, magenta + = ours
  disagree_<k>.png         4-frame strips around edges present in only one of the two graphs
Frames are in TrackMate's (time-reversed) frame numbering; the image shown for frame f is
movie frame T-1-f, i.e. exactly what TrackMate saw.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dictytrack.io import Tracking, load_movie, load_reference  # noqa: E402
from dictytrack import viz  # noqa: E402


class Reversed:
    def __init__(self, mov):
        self.m, self.T = mov, mov.shape[0]

    def __getitem__(self, f):
        return self.m[self.T - 1 - f]


def main(run: Path, n_strips: int = 8):
    out = run / "screens"; out.mkdir(exist_ok=True)
    mov = Reversed(load_movie("timeconvol"))
    ref = load_reference("trial_5")
    sp = pd.read_parquet(run / "spots.parquet"); ed = pd.read_parquet(run / "edges.parquet")
    linked = set(ed.SPOT_SOURCE_ID) | set(ed.SPOT_TARGET_ID)
    ours = Tracking(sp[sp.ID.isin(linked)], ed, {})
    for f in [0, 1500, 2500, 3999]:
        viz.full_frame(mov, f, ref, ours, out / f"full_f{f}.png",
                       title=f"TrackMate frame {f} (movie frame {mov.T - 1 - f})")
    R = set(zip(ref.edges.SPOT_SOURCE_ID, ref.edges.SPOT_TARGET_ID))
    O = set(zip(ed.SPOT_SOURCE_ID, ed.SPOT_TARGET_ID))
    refids = set(ref.spots.ID)
    only_ref = [e for e in R - O]
    only_ours = [e for e in O - R if e[0] in refids and e[1] in refids]
    s = sp.set_index("ID")
    rng = np.random.default_rng(0)
    picks = [("ref_only", e) for e in rng.permutation(only_ref)[: n_strips // 2]] + \
            [("ours_only", e) for e in rng.permutation(only_ours)[: n_strips // 2]]
    for k, (kind, (a, b)) in enumerate(picks):
        a, b = int(a), int(b)
        fa = int(s.FRAME[a]) if a in s.index else int(ref.spots.set_index("ID").FRAME[a])
        src = s.loc[a] if a in s.index else ref.spots.set_index("ID").loc[a]
        frames = range(max(fa - 1, 0), fa + 3)
        viz.strip(mov, frames, ref, ours, (src.POSITION_X, src.POSITION_Y), half=24,
                  path=out / f"disagree_{k}_{kind}.png",
                  suptitle=f"{kind} edge {a}->{b} (frame {fa})")
    print(f"{len(only_ref)} reference-only edges, {len(only_ours)} ours-only edges between reference spots")
    print("wrote", out)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
