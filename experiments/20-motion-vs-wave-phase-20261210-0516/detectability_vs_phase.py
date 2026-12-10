"""Check for exp 20's occupancy-vs-phase result: does the DIC detectability of cells change with the cAMP wave phase?
If cells' DIC contrast changes with their cAMP state (e.g. shape changes during chemotaxis), the detection count --
and hence the occupancy used for the 'boundary question' -- oscillates with phase even if no cell moves.
Per detection (exp 16 cells, coast5_cap run = same detections): wave phase at its patch / frame (exp 19); per phase
bin: mean detection SNR and darkness, fraction added by the temporal-noise rule (the weaker detections), and the
number of detections per valid patch-frame. Restricted to coherent wave frames (osc area > 0.6).
Also the kinematic prediction from continuity: with u(phi) = mean velocity toward the source (exp 20), local density
changes as d rho/dt ~ -u'(phi) (cells converge where their speed toward the source drops along the wave).
usage: detectability_vs_phase.py MOVIE"""
import glob, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
E16 = HERE.parent / "16-dic-tracking-20261208-0213"; E19 = HERE.parent / "19-wave-phase-field-20261210-0458"
sys.path.insert(0, str(HERE.parent))
from dictytrack.run import dump_json, run_dir
m = sys.argv[1]; out = run_dir(HERE, f"detectability-{m}")
R19 = Path(sorted(glob.glob(str(E19 / f"runs/*-field-{m}")))[-1]); d = np.load(R19 / "field.npz"); phi = np.angle(d["z"]); valid = d["valid"]
met = pd.read_csv(R19 / "coherence.csv"); coh = set(met[met.osc_area_frac > 0.6].FRAME)
R16 = sorted(glob.glob(str(E16 / f"runs/*-{m}_dic")))[-1]
c = pd.read_parquet(R16 + "/cells.parquet", columns=["FRAME", "POSITION_X", "POSITION_Y", "SNR", "DARK", "RULE"]); c = c[c.FRAME.isin(coh)]
bi = np.clip((c.POSITION_Y // 8).astype(int), 0, 63).to_numpy(); bj = np.clip((c.POSITION_X // 8).astype(int), 0, 63).to_numpy(); f = c.FRAME.to_numpy()
ok = valid[f, bi, bj]; c = c[ok]; ph = phi[f[ok], bi[ok], bj[ok]]
NB = 12; b = np.clip(((ph + np.pi) / (2 * np.pi) * NB).astype(int), 0, NB - 1)
mid = np.degrees(np.linspace(-np.pi, np.pi, NB + 1)[:-1] + np.pi / NB)
tab = pd.DataFrame({"phase_mid_deg": mid, "mean_SNR": c.groupby(b).SNR.mean().reindex(range(NB)).to_numpy(), "mean_DARK": c.groupby(b).DARK.mean().reindex(range(NB)).to_numpy(),
                    "frac_temporal_rule": c.groupby(b).RULE.apply(lambda r: (r == "temporal").mean()).reindex(range(NB)).to_numpy()})
# detections per valid patch-frame by phase (coherent frames)
fr = np.array(sorted(coh)); V = valid[fr]; P = phi[fr]; PB = np.clip(((P + np.pi) / (2 * np.pi) * NB).astype(int), 0, NB - 1)
cnt = np.zeros(V.shape, np.int32); fi = np.searchsorted(fr, f[ok]); np.add.at(cnt, (fi, bi[ok], bj[ok]), 1)
tab["detections_per_patch"] = np.bincount(PB[V], weights=cnt[V], minlength=NB) / np.maximum(np.bincount(PB[V], minlength=NB), 1)
# kinematic prediction from exp 20's u(phi)
import re; R20 = sorted([r for r in glob.glob(str(HERE / "runs/*")) if re.fullmatch(rf"\d{{8}}-\d{{6}}-{m}", Path(r).name)])[-1]   # the main exp 20 run of this movie
u = pd.read_csv(R20 + "/chemotaxis_vs_phase.csv").mean_A.to_numpy(); occ = pd.read_csv(R20 + "/occupancy_vs_phase.csv").d_occupancy_dt.to_numpy()
du = (np.roll(u, -1) - np.roll(u, 1)) / 2; tab["kinematic_pred_-du_dphi"] = -du; tab["observed_d_occ_dt"] = occ
r_kin = float(np.corrcoef(-du, occ)[0, 1]); r_det = float(np.corrcoef(tab.detections_per_patch, np.cumsum(occ - occ.mean()))[0, 1])
tab.to_csv(out / "detectability_vs_phase.csv", index=False); print(tab.round(4).to_string())
res = {"movie": m, "SNR_range_rel": float((tab.mean_SNR.max() - tab.mean_SNR.min()) / tab.mean_SNR.mean()), "DARK_range_rel": float((tab.mean_DARK.max() - tab.mean_DARK.min()) / tab.mean_DARK.mean()),
       "temporal_rule_frac_range": [float(tab.frac_temporal_rule.min()), float(tab.frac_temporal_rule.max())],
       "detections_per_patch_range_rel": float((tab.detections_per_patch.max() - tab.detections_per_patch.min()) / tab.detections_per_patch.mean()),
       "corr_kinematic_prediction_vs_observed": r_kin}
dump_json(res, out / "summary.json"); print(res)
