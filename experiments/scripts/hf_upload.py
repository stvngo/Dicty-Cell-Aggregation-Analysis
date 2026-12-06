"""Mirror raw movies + TrackMate CSVs to a PRIVATE Hugging Face dataset under the logged-in user.

usage: python scripts/hf_upload.py [--repo-name dicty-aggregation-tracking] [--dry-run]
Requires `hf auth login` on this machine. Never makes the repo public.
"""
import argparse, hashlib, json, sys
from pathlib import Path
from huggingface_hub import HfApi

REPO = Path(__file__).resolve().parents[2]
FILES = {  # local path -> path in the dataset repo
    **{p: f"raw/{p.name}" for p in sorted((REPO / "data/raw").glob("*.tif"))},
    **{p: f"trackmate/trial_5/{p.name}" for p in sorted((REPO / "results/trial_5").glob("highdensity_*.csv"))},
    **{p: f"trackmate/trial_4/{p.name}" for p in sorted((REPO / "results/trial_4").glob("*.csv"))},
}
CARD = """---
license: other
pretty_name: Dictyostelium aggregation movies and TrackMate tracks (Rappel lab, UCSD)
---
# Dictyostelium aggregation movies + TrackMate tracks (private)

Unpublished data, Rappel lab (UCSD Physics). Do not redistribute.

* `raw/Capture 4 - Position 1_..._C1.tif`, `raw/highdensity_timeconvol.tif`: the high-density movie
  (4000 frames, 512×512, 15 s/frame, 3.731309 µm/px); timeconvol = c0 convolved over time (cAMP wave removed).
* `raw/5_1*.tif`, `raw/5_2*.tif`, `raw/31_2*.tif`: additional movies (fluorescence, DIC, time-convolved).
* `trackmate/trial_5/`: TrackMate spots/edges/tracks of highdensity_timeconvol (threshold detector 99, AREA>=19,
  Advanced Kalman Tracker; tracked on the TIME-REVERSED stack: CSV frame f = movie frame 3999-f).
  4 header rows: `pd.read_csv(p, header=0, skiprows=[1, 2, 3])`.
* `trackmate/trial_4/`: TrackMate tracks of the inverted c1 channel (forward time, µm units).

Code and experiment logs: github.com/stvngo/Dicty-Cell-Aggregation-Analysis, branch `experiments/tracking`.
`MANIFEST.json` lists sizes and SHA-256 of every file.
"""

def sha256(p, bs=1 << 24):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while (b := f.read(bs)):
            h.update(b)
    return h.hexdigest()

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--repo-name", default="dicty-aggregation-tracking")
    ap.add_argument("--dry-run", action="store_true"); a = ap.parse_args()
    api = HfApi(); user = api.whoami()["name"]; repo_id = f"{user}/{a.repo_name}"
    manifest = {dst: {"bytes": src.stat().st_size, "sha256": sha256(src)} for src, dst in FILES.items()}
    print(json.dumps({"repo": repo_id, "n_files": len(manifest), "GB": sum(v["bytes"] for v in manifest.values()) / 1e9}))
    if a.dry_run:
        return
    api.create_repo(repo_id, repo_type="dataset", private=True, exist_ok=True)
    info = api.repo_info(repo_id, repo_type="dataset")
    if not info.private:
        sys.exit(f"refusing to upload: {repo_id} exists and is NOT private")
    stage = REPO / "experiments/_cache/hf_stage"; stage.mkdir(parents=True, exist_ok=True)
    (stage / "README.md").write_text(CARD); (stage / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))
    for src, dst in FILES.items():  # hard links: no extra disk space
        t = stage / dst; t.parent.mkdir(parents=True, exist_ok=True)
        if not t.exists():
            t.hardlink_to(src)
    if hasattr(api, "upload_large_folder"):          # huggingface_hub < 2
        api.upload_large_folder(repo_id=repo_id, repo_type="dataset", folder_path=stage)
    else:                                             # >= 2: upload_folder handles large files (Xet)
        api.upload_folder(repo_id=repo_id, repo_type="dataset", folder_path=stage,
                          commit_message="Raw movies + TrackMate CSVs (see MANIFEST.json)")
    remote = {f.path: f.size for f in api.list_repo_tree(repo_id, repo_type="dataset", recursive=True) if hasattr(f, "size")}
    bad = [d for d, v in manifest.items() if remote.get(d) != v["bytes"]]
    print("verified sizes:", "OK" if not bad else f"MISMATCH {bad}")

if __name__ == "__main__":
    main()
