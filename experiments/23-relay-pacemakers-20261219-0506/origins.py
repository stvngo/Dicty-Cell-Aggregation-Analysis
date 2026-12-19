"""Experiment 23, part A: where do the cAMP waves start, and do aggregates later form there?

On exp 21's validated field (V2; exp 19 phase z; noise-corrected W = 7 directions):
* Source score = divergence of the propagation direction n (div n > 0: waves emanate; < 0: waves converge / collide).
* Phase leaders = valid patches whose phase is AHEAD of all valid 8-neighbours (they fire first; wave origins at
  that instant). Leader rate = leader frames / valid frames.
Both averaged per 250-frame window. Late aggregates = fraction of frames in the last quarter of the movie in which a
block is covered by exp 16 clusters. Test per early window: Spearman correlation between the source score and late
aggregate occupancy across blocks; null = the same with the aggregate map rotated / flipped (7 symmetric copies).
usage: origins.py MOVIE"""
import glob, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from scipy import stats
HERE = Path(__file__).resolve().parent; EXP = HERE.parent; E21 = EXP / "21-phase-qc-20261219-0336"
sys.path.insert(0, str(E21)); sys.path.insert(0, str(EXP))
import qc_lib as Q
from dictytrack.run import dump_json, provenance, run_dir
WIN = 250


def main():
    m = sys.argv[1]; out = run_dir(HERE, f"origins-{m}")
    z = np.load(Q.latest(Q.E19 / f"runs/*-field-{m}") + "/field.npz")["z"]; v2 = np.load(Q.latest(E21 / f"runs/*-v2-{m}") + "/valid_v2.npz")["valid_v2"]
    T, nb, _ = z.shape
    ux, uy, *_ = Q.directions(z, v2, 7)
    div = np.gradient(ux, axis=2) + np.gradient(uy, axis=1)            # per block; nan where directions undefined
    ph = np.angle(z); lead = np.ones(v2.shape, bool); nval = np.zeros(v2.shape, np.int16)
    wrap = lambda d: (d + np.pi) % (2 * np.pi) - np.pi
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == dx == 0: continue
            pn = np.roll(np.roll(ph, dy, 1), dx, 2); vn = np.roll(np.roll(v2, dy, 1), dx, 2)
            ahead = wrap(ph - pn) > 0
            lead &= ~vn | ahead; nval += vn
    lead &= v2 & (nval >= 5); lead[:, [0, -1], :] = False; lead[:, :, [0, -1]] = False
    # late aggregate occupancy
    R16 = Q.latest(Q.E16 / f"runs/*-{m}_dic"); lab = np.load(R16 + "/labels.npz")["labels"]
    late = lab[int(0.75 * T):] > 0; agg = late.reshape(late.shape[0], nb, 8, nb, 8).mean(axis=(2, 4)).mean(0); del lab, late
    cl = pd.read_parquet(R16 + "/clusters.parquet", columns=["FRAME", "CLUSTER_ID", "POSITION_X", "POSITION_Y", "PERSISTENT"])
    births = cl[cl.PERSISTENT].sort_values("FRAME").groupby("CLUSTER_ID").first()
    syms = [lambda a: np.rot90(a, 1), lambda a: np.rot90(a, 2), lambda a: np.rot90(a, 3), np.fliplr, np.flipud, lambda a: a.T, lambda a: np.rot90(a, 2).T]
    rows, maps = [], {}
    for lo in range(0, T - WIN + 1, WIN):
        w = slice(lo, lo + WIN); vf = v2[w].mean(0)
        src = np.where(vf >= 0.3, np.nanmean(np.where(np.isfinite(div[w]), div[w], np.nan), axis=0), np.nan)
        lr = np.where(vf >= 0.3, lead[w].sum(0) / np.maximum(v2[w].sum(0), 1), np.nan)
        maps[lo] = (src, lr, vf)
        ok = np.isfinite(src); r = stats.spearmanr(src[ok], agg[ok])[0] if ok.sum() > 50 else np.nan
        null = [stats.spearmanr(src[ok], s(agg)[ok])[0] for s in syms] if ok.sum() > 50 else []
        okl = np.isfinite(lr); rl = stats.spearmanr(lr[okl], agg[okl])[0] if okl.sum() > 50 else np.nan
        rsl = stats.spearmanr(src[ok & okl], lr[ok & okl])[0] if (ok & okl).sum() > 50 else np.nan
        rows.append({"frames": f"{lo}-{lo + WIN}", "lo": lo, "valid_blocks": int(ok.sum()), "rho_source_vs_late_aggregates": r, "null_min": float(np.min(null)) if null else np.nan,
                     "null_max": float(np.max(null)) if null else np.nan, "rho_leaders_vs_late_aggregates": rl, "rho_source_vs_leaders": rsl,
                     "leader_frac_of_valid": float(lead[w].sum() / max(v2[w].sum(), 1))})
    df = pd.DataFrame(rows); df.to_csv(out / "origins_vs_aggregates.csv", index=False); print(df.round(3).to_string(index=False))
    np.savez_compressed(out / "maps.npz", **{f"src_{k}": v[0] for k, v in maps.items()}, **{f"lead_{k}": v[1] for k, v in maps.items()}, agg=agg)
    # figure: source maps for windows with a measurable wave, late aggregates as contours, persistent-cluster births as dots
    good = [lo for lo in maps if np.isfinite(maps[lo][0]).sum() > 300][:8]
    fig, ax = plt.subplots(2, max(len(good), 1), figsize=(3.6 * max(len(good), 1), 7.4), dpi=90, squeeze=False)
    for c, lo in enumerate(good):
        src, lr, vf = maps[lo]
        im = ax[0, c].imshow(src, cmap="RdBu_r", vmin=-0.15, vmax=0.15); ax[0, c].contour(agg, levels=[0.2], colors="k", linewidths=1)
        b = births[(births.FRAME >= lo)]; ax[0, c].plot(b.POSITION_X / 8, b.POSITION_Y / 8, "g.", ms=3)
        ax[0, c].set_title(f"frames {lo}-{lo + WIN}: source score", fontsize=8)
        ax[1, c].imshow(lr, cmap="magma", vmin=0, vmax=0.1); ax[1, c].contour(agg, levels=[0.2], colors="c", linewidths=1); ax[1, c].set_title("phase-leader rate", fontsize=8)
        for a in ax[:, c]: a.set_xticks([]); a.set_yticks([])
    fig.suptitle(f"{m}: wave sources (red: waves emanate; blue: waves converge) vs where aggregates sit late (black/cyan contour); green dots = later persistent-cluster births", fontsize=9)
    fig.tight_layout(); fig.savefig(out / "source_maps.png"); plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 3.6), dpi=100)
    ax.fill_between(df.lo + WIN / 2, df.null_min, df.null_max, color="grey", alpha=.3, label="null (aggregate map rotated / flipped)")
    ax.plot(df.lo + WIN / 2, df.rho_source_vs_late_aggregates, "o-", label="source score vs late aggregates"); ax.plot(df.lo + WIN / 2, df.rho_leaders_vs_late_aggregates, "s--", label="leader rate vs late aggregates")
    ax.axhline(0, color="k", lw=.6); ax.set_xlabel("frame (window centre)"); ax.set_ylabel("Spearman rho across blocks"); ax.legend(fontsize=7); ax.set_title(f"{m}: do waves start where aggregates later sit?", fontsize=9)
    fig.tight_layout(); fig.savefig(out / "origins_vs_aggregates.png"); plt.close(fig)
    dump_json({"provenance": provenance(), "movie": m, "windows": rows}, out / "summary.json")


if __name__ == "__main__":
    main()
