# Shareable report: Capture 4 tracker comparison

`report.py` is a [marimo](https://marimo.io) notebook. It presents this analysis as a report for readers who
did not run it:

* summary of the findings;
* data and methods;
* one section per analysis, where every figure has a caption and an interpretation;
* where the trackers disagree;
* caveats.

All code cells are hidden, so the page shows only prose, figures and tables.

## How to open

You only need [uv](https://docs.astral.sh/uv/). The notebook declares its dependencies inline (PEP 723):
marimo, numpy, pandas, matplotlib and pyarrow. `--sandbox` installs them into an isolated environment.

```bash
# from the repo root (or give the path from wherever you are)
uvx marimo run --sandbox experiments/analysis/capture4-tracker-comparison-20261207-0020/report.py

# static, code-free HTML file to send around
uvx marimo export html --sandbox --no-include-code \
    experiments/analysis/capture4-tracker-comparison-20261207-0020/report.py -o capture4-report.html
```

The notebook is self-contained within this folder. It reads only `data/`, through `plots_report.py` next to it.
It needs no raw tracks, no `dictytrack` and no rappel paths, so copying this folder to another machine is
enough. Section 1 has a tracker selector for the mean-cosine figure; a static HTML export shows the default
selection.

## Files added for the report

The rest of the folder (`README.md`, `compute.py`, `plots.py`, `registry.py`, `data/`, `figures/`, `logs/`)
is unchanged.

| file | what |
|---|---|
| `report.py` | the marimo report |
| `plots_report.py` | figure functions used by the report, with short one-line titles; explanations live in the report's captions |
| `figures_report/` | static PNG copies of the report figures |
| `REPORT.md` | this note |

`plots_report.py` copies the constants and tracker colours of `compute.py` / `registry.py` so that it can run
without them. On rappel, the following command verifies that the copies still match:

```bash
../../.venv/bin/python plots_report.py --check
```

The check also confirms that the MSD α fits reproduce `data/key_numbers.json`, and the command rewrites
`figures_report/`.

## Figures (`figures_report/`; numbering as in `figures/`)

| # | file | title |
|---|---|---|
| 1 | `01_mean_cosine_vs_time.png` | Mean cosine vs time |
| 2 | `02_extreme_cosine_fractions.png` | Extreme-cosine fractions vs time |
| 3 | `03_cos_time_hist2d_colnorm.png` | Cosine distribution vs time (column-normalised) |
| 4 | `04_cos_time_ratio_to_isotropic.png` | Cosine distribution relative to isotropic (Δt = 5 frames) |
| 5 | `05_cos_time_3d_ratio_surface.png` | Observed / isotropic cosine ratio, 3D view (Δt = 5 frames) |
| 6 | `06_msd_track_relative.png` | Track-relative MSD |
| 7 | `07_msd_time_windows.png` | Time-averaged MSD by movie phase |
| 8 | `08_nn_inter_cluster_distance.png` | Inter-cluster nearest-neighbour distance |
| 9 | `09_nn_cell_spacing.png` | Cell–cell nearest-neighbour distance |
| 10 | `10_objects_per_frame.png` | Linked objects per frame |
| 11 | `11_speed_distributions.png` | Speed distributions (Δt = 5 frames) |
| 12 | `12_stationary_edges_and_speed.png` | Stationary edges and median speed |
| 13 | `13_early_direction_histogram.png` | Displacement directions, frames 0–300 |

They show the same data as `figures/`, with these changes:

* short titles, with the explanations moved into the report's captions;
* larger fonts;
* plain tick labels on log axes;
* legends moved off the data;
* Fig. 2's y range extended to 0.6, so that the ≥ 1000 px² cluster peak (0.54) is no longer clipped;
* in Fig. 5, sample-starved bins are drawn grey instead of in data colours.
