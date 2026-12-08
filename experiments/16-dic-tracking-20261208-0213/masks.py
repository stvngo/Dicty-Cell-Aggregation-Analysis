"""Exclusion masks for DIC tracking (exp 16), written to masks/<movie>.npz (+ masks/masks.json) and checked visually.

* Dish edge (all movies): the round edge of the petri dish / illumination field is dark for the whole movie (top-right
  corner). Pixels whose whole-movie mean (60 frames, each divided by its median) is < EDGE_LEVEL after 4 px smoothing,
  in components touching the image border, dilated by EDGE_DILATE px. The darkness detector compares each pixel with its
  local background, so the steep edge makes false "dark" responses there.
* Foreign organism / crystals (31_2 only): straight needle-like rods that grow in from the right edge, plus a
  crystalline mass in the top-right corner. Placed by hand from 16 px-grid zooms of frames 59, 1037, 1925 and 2933
  (`look_zoom.py`): two rods as bands of half-width ROD_HALF_WIDTH px around a segment, and a polygon for the corner.
  Static: the final extent is masked for the whole movie (it is <= ~5% of the field; cells crossing it are lost there).
Also reports exp 14's detection density inside / outside each mask (spots per 1000 px^2 per frame).
"""
import glob, json, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from matplotlib.path import Path as MPath
from scipy import ndimage as ndi
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from dictytrack.io import load_movie
from dictytrack.run import dump_json, provenance, run_dir

EDGE_LEVEL, EDGE_DILATE, ROD_HALF_WIDTH = 0.55, 6, 9
ORGANISM = {"31_2_dic": {"rods": [[[268, 333], [511, 236]], [[456, 233], [511, 202]]],
                         "polygons": [[[416, 0], [511, 0], [511, 150], [497, 150], [470, 100]]]}}
E14 = {"5_1_dic": "5_1_timeconvol", "5_2_dic": "5_2_timeconvol", "31_2_dic": "31_2_timeconvol"}


def rod_mask(a, b, w, H=512, W=512):
    yy, xx = np.mgrid[0:H, 0:W]; a = np.asarray(a, float); b = np.asarray(b, float); d = b - a
    t = np.clip(((xx - a[0]) * d[0] + (yy - a[1]) * d[1]) / (d @ d), 0, 1)
    return np.hypot(xx - (a[0] + t * d[0]), yy - (a[1] + t * d[1])) <= w


def poly_mask(pts, H=512, W=512):
    yy, xx = np.mgrid[0:H, 0:W]
    return MPath(pts).contains_points(np.c_[xx.ravel(), yy.ravel()]).reshape(H, W)


def build(m):
    mv = load_movie(m); T, H, W = mv.shape
    fr = np.linspace(0, T - 1, 60).astype(int)
    mean = np.mean([np.asarray(mv[f]).astype(np.float32) / np.median(mv[f]) for f in fr], axis=0)
    low = ndi.gaussian_filter(mean, 4) < EDGE_LEVEL
    lab, n = ndi.label(low); border = set(np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])) - {0}
    edge = ndi.binary_dilation(np.isin(lab, list(border)), iterations=EDGE_DILATE)
    org = np.zeros((H, W), bool)
    spec = ORGANISM.get(m, {})
    for a, b in spec.get("rods", []): org |= rod_mask(a, b, ROD_HALF_WIDTH, H, W)
    for pts in spec.get("polygons", []): org |= poly_mask(pts, H, W)
    return mean, edge, org


def main():
    out = run_dir(HERE, "masks"); (HERE / "masks").mkdir(exist_ok=True); rows = []
    for m in ["5_1_dic", "5_2_dic", "31_2_dic"]:
        mean, edge, org = build(m); excl = edge | org
        np.savez_compressed(HERE / "masks" / f"{m}.npz", edge=edge, organism=org, exclude=excl)
        R = [r for r in sorted(glob.glob(str(HERE.parent / f"14-*/runs/*-{E14[m]}"))) if "superseded" not in r][-1]
        sp = pd.read_parquet(R + "/spots.parquet", columns=["FRAME", "POSITION_X", "POSITION_Y"]); T = sp.FRAME.max() + 1
        xi = np.clip(sp.POSITION_X.round().astype(int), 0, 511); yi = np.clip(sp.POSITION_Y.round().astype(int), 0, 511)
        for name, mk in [("dish edge", edge), ("organism", org), ("outside masks", ~excl)]:
            if mk.sum() == 0: continue
            n = int(mk[yi, xi].sum())
            rows.append({"movie": m, "region": name, "area_frac": round(float(mk.mean()), 4), "exp14_spots_per_1000px2_per_frame": round(1000 * n / mk.sum() / T, 3)})
        mv = load_movie(m); Tm = mv.shape[0]
        fig, ax = plt.subplots(1, 3, figsize=(16, 5.6), dpi=90)
        for a, f in zip(ax, [int(.02 * Tm), int(.5 * Tm), Tm - 1]):
            img = np.asarray(mv[f]).astype(float); a.imshow(img, cmap="gray", vmin=np.percentile(img, .5), vmax=np.percentile(img, 99.5))
            a.contour(edge, levels=[.5], colors="r", linewidths=1); a.contour(org, levels=[.5], colors="#ff2bd6", linewidths=1)
            a.set_title(f"{m} frame {f}: red = dish-edge mask, magenta = organism mask", fontsize=8); a.set_xticks([]); a.set_yticks([])
        fig.tight_layout(); fig.savefig(out / f"masks_{m}.png"); plt.close(fig)
    df = pd.DataFrame(rows); df.to_csv(out / "mask_density.csv", index=False); print(df.to_string())
    spec = {"EDGE_LEVEL": EDGE_LEVEL, "EDGE_DILATE": EDGE_DILATE, "ROD_HALF_WIDTH": ROD_HALF_WIDTH, "ORGANISM": ORGANISM}
    (HERE / "masks" / "masks.json").write_text(json.dumps(spec, indent=1))
    dump_json({"provenance": provenance(), **spec, "density": rows}, out / "summary.json")


if __name__ == "__main__":
    main()
