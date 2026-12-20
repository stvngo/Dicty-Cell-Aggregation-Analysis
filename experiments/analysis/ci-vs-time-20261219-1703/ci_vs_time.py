"""Chemotaxis index vs time for 5_1, 5_2, 31_2 against the LOCAL cAMP wave direction.
CI = mean of v_hat . (-n_hat): +1 = moving straight toward the wave source (against the propagation direction n);
OPPOSITE sign to the edge-features notebooks' cosine (there -1 = toward the source).
Velocity: exp 20 samples (5-frame displacement along exp 17 DIC tracklets, moving cells, >= 0.5 px / 5 frames).
Direction: exp 19 phase field, exp 21 V2 validity, noise-corrected W = 7 directions (qc_lib.directions).
Bins of 50 frames (12.5 min, about two cAMP periods); 95% CI by bootstrap over 128 x 128 px regions within each bin.
Lower strip: fraction of the field with a validated wave (exp 21 V2).
Bins where < 15% of the field has a validated wave, or < 4 regions contribute, are drawn faint (unreliable); the peak is
quoted from reliable bins only (a first version clipped the y axis at 0.35 and quoted peaks from such bins)."""
import glob, re, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
EXP = Path.home() / "research/dicty/experiments"; sys.path.insert(0, str(EXP / "21-phase-qc-20261219-0336")); sys.path.insert(0, str(EXP))
import qc_lib as Q
HERE = Path(__file__).resolve().parent; BIN = 50; rng = np.random.default_rng(0)
fig, axes = plt.subplots(3, 1, figsize=(11, 9.5), dpi=130, sharex=True); rows = []
for ax, m, col in zip(axes, ["5_1", "5_2", "31_2"], ["C0", "C1", "C2"]):
    z = np.load(Q.latest(Q.E19 / f"runs/*-field-{m}") + "/field.npz")["z"]; v2 = np.load(sorted(glob.glob(str(EXP / f"21-phase-qc-20261219-0336/runs/*-v2-{m}")))[-1] + "/valid_v2.npz")["valid_v2"]
    ux, uy, *_ = Q.directions(z, v2, 7); T = z.shape[0]; del z
    v = pd.read_parquet(Q.exp20_run(m) + "/velocity_samples.parquet", columns=["FRAME", "x", "y", "vx", "vy", "moving"]); v = v[v.moving]
    t = v.FRAME.to_numpy(); bi = np.clip((v.y.to_numpy() // 8).astype(int), 0, 63); bj = np.clip((v.x.to_numpy() // 8).astype(int), 0, 63)
    nX, nY = ux[t, bi, bj], uy[t, bi, bj]; ok = v2[t, bi, bj] & np.isfinite(nX) & np.isfinite(nY)
    A = -(v.vx.to_numpy() * nX + v.vy.to_numpy() * nY)
    d = pd.DataFrame({"b": t[ok] // BIN, "reg": (bi[ok] // 16) * 4 + bj[ok] // 16, "A": A[ok]})
    g = d.groupby(["b", "reg"]).A.agg(["sum", "size"]).reset_index()
    out = []
    for b, gg in g.groupby("b"):
        n = gg["size"].sum()
        if n < 200 or len(gg) < 3: continue
        S, C = gg["sum"].to_numpy(), gg["size"].to_numpy(); bs = [(lambda k: S[k].sum() / C[k].sum())(rng.integers(0, len(S), len(S))) for _ in range(300)]
        out.append({"movie": m, "frame_mid": (b + 0.5) * BIN, "ci": S.sum() / C.sum(), "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5), "n": int(n), "regions": len(gg)})
    o = pd.DataFrame(out); rows.append(o)
    area = v2.reshape(T, -1).mean(1); tm = np.arange(T) * 15 / 60
    o["area"] = [area[int(f - BIN / 2):int(f + BIN / 2)].mean() for f in o.frame_mid]; o["reliable"] = (o.area >= 0.15) & (o.regions >= 4)
    rel = o.where(o.reliable)
    ax.plot(o.frame_mid * 15 / 60, o.ci, ":", color=col, lw=1, alpha=.5)
    ax.fill_between(rel.frame_mid * 15 / 60, rel.lo, rel.hi, color=col, alpha=.25, lw=0); ax.plot(rel.frame_mid * 15 / 60, rel.ci, "-", color=col, lw=1.8, label=f"{m}")
    ax.axhline(0, color="k", lw=.6); ax.set_ylabel("chemotaxis index\nmean cos(velocity, toward source)", fontsize=8); ax.set_ylim(-0.1, 0.5)
    a2 = ax.twinx(); a2.fill_between(tm, 0, pd.Series(area).rolling(25, center=True, min_periods=1).mean(), color="grey", alpha=.15, lw=0); a2.set_ylim(0, 3.2); a2.set_yticks([0, 0.5, 1]); a2.set_ylabel("validated wave area\n(fraction of field)", fontsize=7, color="grey")
    ax.set_zorder(a2.get_zorder() + 1); ax.patch.set_visible(False)
    k = o[o.reliable].ci.idxmax(); ax.set_title(f"{m}: peak {o.ci[k]:.2f} (95% CI {o.lo[k]:.2f}-{o.hi[k]:.2f}) at {o.frame_mid[k] * 15 / 60:.0f} min (frame {int(o.frame_mid[k])}); dotted = unreliable bins (little or no validated wave)", fontsize=8.5, loc="left")
axes[-1].set_xlabel("time (min)")
fig.suptitle("Chemotaxis toward the local cAMP wave source vs time (+1 = straight toward the source; 0 = random)\nband = 95% CI over 128-px regions; grey = fraction of the field with a validated wave (no index where there is none)", fontsize=9.5)
fig.tight_layout(); fig.savefig(HERE / "ci_vs_time.png"); pd.concat(rows).to_csv(HERE / "ci_vs_time.csv", index=False); R_ = pd.concat(rows); print(R_[R_.reliable].groupby("movie").apply(lambda x: x.nlargest(2, "ci")[["frame_mid", "ci", "lo", "hi", "area"]], include_groups=False).round(3))
