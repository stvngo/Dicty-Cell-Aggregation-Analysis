# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo>=0.20",
#     "numpy>=1.26",
#     "pandas>=2.2",
#     "matplotlib>=3.8",
#     "pyarrow>=16",
# ]
# ///
"""Capture 4 tracker comparison: shareable marimo report.

Open with (only uv needed; run from anywhere):
    uvx marimo run --sandbox experiments/analysis/capture4-tracker-comparison-20261207-0020/report.py
Static HTML without code:
    uvx marimo export html --sandbox --no-include-code report.py -o report.html

Reads only data/ next to this file (via plots_report.py in the same folder); no raw tracks, no dictytrack.
"""

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="Capture 4: tracker comparison")


@app.cell(hide_code=True)
def _():
    import base64
    import io
    import math
    import sys
    from pathlib import Path

    import marimo as mo
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    HERE = Path(mo.notebook_dir() or Path(__file__).resolve().parent)
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    import plots_report as pr

    DATA = HERE / "data"
    K = pr.key_numbers(DATA)
    S = {k: pr.summary(DATA, k) for k in pr.TRACKERS}
    T = pr.TRACKERS

    def show(fig):
        """render a matplotlib figure to an inline PNG that scales with the page width."""
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
        plt.close(fig)
        b64 = base64.b64encode(buf.getvalue()).decode()
        return mo.Html(f'<img src="data:image/png;base64,{b64}" style="width:100%;height:auto" alt="figure"/>')

    def num(x, nd=2, signed=False):
        """format a number; None/NaN -> n/a."""
        if x is None or (isinstance(x, float) and math.isnan(x)):
            return "n/a"
        return (f"{x:+.{nd}f}" if signed else f"{x:.{nd}f}").replace("-", "−")

    def md_table(header, rows):
        out = ["| " + " | ".join(header) + " |", "|:---|" + "|".join(["---:"] * (len(header) - 1)) + "|"]
        out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
        return "\n".join(out)

    MC = K["mean_cosine"]
    return DATA, K, MC, S, T, md_table, mo, num, pr, show


@app.cell(hide_code=True)
def _(MC, S, mo, num):
    _early_cell = [S[k]["dt5"]["early_0_300"] for k in ["trackmate", "A", "B", "2L300_cells"]]
    _pmin = min(min(e["p_cos_lt_m095"], e["p_cos_gt_095"]) for e in _early_cell)
    _pmax = max(max(e["p_cos_lt_m095"], e["p_cos_gt_095"]) for e in _early_cell)
    mo.md(
        f"""
    # Capture 4: do the physics read-outs depend on the tracker?

    *Dictyostelium discoideum* aggregation movie "Capture 4 – Position 1" (`highdensity_timeconvol` rendering,
    4000 frames). Analysis of 2026-12-07; this page is generated from the committed tables in `data/`.

    ## Summary

    We compared seven tracker outputs on the same movie. There is no ground truth on the real movie, so the
    evidence is agreement between trackers. The questions were whether the physics conclusions of
    `analysis/edge-features-3.ipynb` depend on the tracker: wave-alignment cosine vs time (including the
    "early −1 peak"), mean-squared displacement (MSD) and nearest-neighbour distances.

    * **Every tracker finds the same chemotactic episode.** The mean cosine between velocity and the wave
      direction turns negative at about frame 750 and recovers by about frame 1600–1800. At Δt = 5 frames its
      minimum is {num(MC["trackmate"]["dt5"]["min_mean_cos"])} for TrackMate (bin starting at frame
      {MC["trackmate"]["dt5"]["min_bin_start_frame"]}), {num(MC["A"]["dt5"]["min_mean_cos"])} to
      {num(MC["2L300_cells"]["dt5"]["min_mean_cos"])} for the cell-level trackers (frame
      {MC["A"]["dt5"]["min_bin_start_frame"]}) and {num(MC["2L300_clusters"]["dt5"]["min_mean_cos"])} for
      two-level clusters ≥ 300 px² (frame {MC["2L300_clusters"]["dt5"]["min_bin_start_frame"]}).
    * **Cluster-level objects align more strongly and later than single cells**, so a single "chemotaxis index
      vs time" curve depends on which objects are averaged. TrackMate's spots mix bright cells and aggregates
      and fall in between.
    * **There is no early chemotactic signal** in any tracker or velocity definition. In frames 0–300 the
      fractions P(cos < −0.95) and P(cos > +0.95) lie between {num(_pmin, 3)} and {num(_pmax, 3)} for
      TrackMate and the cell-level trackers (Δt = 5), against 0.101 for isotropic motion. The early "peak at −1"
      is the arcsine pile-up of an isotropic direction distribution and appears equally at +1.
    * **MSD:** long-lag motion is strongly superdiffusive in the episode (α ≈ 1.4 for cells, 1.7–1.8 for
      cluster objects) and near-diffusive or subdiffusive before and after it, for every tracker.
    * **Nearest-neighbour distance depends on what counts as a "cluster".** Aggregates ≥ 1000 px² are the same
      objects in TrackMate, B and the two-level tracker and sit about 390 µm apart in the episode and about
      640 µm apart once four remain. Free cells stay about 30 µm apart through the episode, although their number
      falls about 4×.
    * **Main caveat:** the time-convolved rendering averages positions over about 13 minutes, so every
      velocity here is a ~13-minute average and short-lag MSD exponents are shaped by the filter.
    """
    )


@app.cell(hide_code=True)
def _(S, T, md_table, mo):
    _desc = {
        "trackmate": "Fiji TrackMate trial_5: threshold-99 regions (any size ≥ 19 px²) + Advanced Kalman Tracker. Reference.",
        "replica": "Native re-implementation of the same TrackMate detector and tracker (exp 02).",
        "A": "Laplacian-of-Gaussian (LoG) spot detector + Kalman linking with gap closing (exp 08).",
        "B": "Hybrid: threshold-99 regions ≥ 1000 px² as one object each, LoG spots elsewhere (exp 08).",
        "2L300_cells": "Two-level tracker (exp 10), cell level: LoG cells outside clusters ≥ 300 px².",
        "2L300_clusters": "Two-level tracker (exp 10), cluster level: regions ≥ 300 px².",
        "2L1000_clusters": "Two-level tracker (exp 10), cluster level: regions ≥ 1000 px².",
        "2L1000_cells": "Two-level tracker (exp 10), cell level outside clusters ≥ 1000 px². Shown only in Fig. 9.",
    }
    _rows = []
    for _k, _t in T.items():
        _s = S[_k]
        _rows.append([
            _t.label, _t.level, _desc[_k], f"{_s['n_spots']:,}", f"{_s['n_edges']:,}", f"{_s['n_chains_ge2']:,}",
            f"{_s['n_dt5_pairs']:,}", f"{100 * _s['edge']['frac_zero']:.2f}%",
        ])
    _table = md_table(["tracker", "level", "what it is", "spots", "edges", "linear tracklets (≥ 2 spots)",
                       "Δt = 5 pairs", "zero-length edges"], _rows)
    mo.md(
        f"""
    ## Data and methods

    **Movie.** "Capture 4 – Position 1": 4000 frames, **15 s per frame** (4000 frames = 1000 min),
    **3.731309 µm per pixel**. Cells aggregate toward the **top right**, where the cAMP source is. cAMP waves
    travel from the top right to the bottom left. All trackers ran on the `highdensity_timeconvol` rendering.
    Each frame of that rendering is about a 5 × 5 max filter plus a centred 51-frame box average of the raw
    fluorescence (exp 03 fit), so positions are low-pass filtered over 51 × 15 s ≈ 13 min.

    **Trackers.** Every table was converted to forward movie time (frame 0 … 3999), with edges pointing from the
    earlier spot to the later one. TrackMate trial_5 was tracked on a time-reversed stack, so its frames were
    un-reversed and edge sources and targets swapped. "Level" says what one object is:
    **cluster** = one object per thresholded region or aggregate; **cell** = one LoG spot ≈ one cell;
    **mixed** = both kinds in one graph. The two levels of the two-level tracker are analysed as separate
    trackers.

    {_table}

    **Conventions** (as in `analysis/edge-features-3.ipynb`):

    * **Coordinates.** Tables use image coordinates (x right, y down). Every displacement is flipped to math
      coordinates (y up) by **negating Δy (V_y)**.
    * **Velocity per edge:** displacement between two linked spots divided by the edge's Δt. For TrackMate about
      1% of edges span more than one frame (Kalman gap closing).
    * **Velocity over Δt = 5 frames:** displacement between a spot and the spot of the **same linear tracklet**
      exactly 5 frames (75 s) later. A *linear tracklet* is a maximal chain whose interior nodes have one
      incoming and one outgoing edge; merges and splits end it.
    * **Units.** Velocities are computed in µm/s (px × 3.731309 / (15 s × Δt)); speeds are reported in
      **µm/min** (= 60 × µm/s). MSD is in µm² and lags in minutes.
    * **Wave direction and cosine.** The wave is the fixed unit vector **ŵ = (−0.875, −0.485)** in math
      coordinates, pointing down-left. For each displacement, **cos θ = v̂ · ŵ**. **cos θ ≈ −1 means moving
      against the wave, toward the top-right cAMP source (chemotaxis)**; cos θ ≈ +1 means moving with the wave.
      Zero-length displacements have no direction and are excluded from every cosine and angle statistic.
    * **Binning.** Each velocity sample is placed at the time midpoint of its two spots and binned into
      **50-frame bins (12.5 min)**. Bins with fewer than 30 samples are not drawn.
    * **Isotropic reference.** The "random direction" baseline used by Figs. 2, 4, 5 and 13 (for example the
      value 0.101) is defined and derived in the box **"The isotropic baseline"** right below.
    * **Movie phases.** Frames 0–700 (pre-aggregation), **750–1600 (chemotactic episode)**, 1600–4000 (late
      aggregates).

    All figures below are drawn live from `data/` by `plots_report.py`. Static copies are in `figures_report/`.
    """
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### The isotropic baseline: what "0.101" and "observed ÷ isotropic" mean

    This is a different calculation from the earlier notebooks (`edge-features-3` plotted raw counts per cosine
    bin). Here every cosine statistic is compared with what **randomly directed motion** would give.

    **Physics.** *Dictyostelium* aggregation is driven by relayed cAMP waves that travel **outward** from the
    aggregation centre. Cells chemotax **up** the cAMP gradient, i.e. **against** the direction the wave travels.
    So the angle θ between a cell's displacement $\mathbf{v}$ and the wave direction $\hat{\mathbf{w}}$ measures
    chemotaxis:

    $$c \;=\; \cos\theta \;=\; \hat{\mathbf{v}}\cdot\hat{\mathbf{w}}, \qquad c=-1 \;\Rightarrow\; \text{moving straight toward the source.}$$

    **Null hypothesis: no chemotaxis.** If motion has no preferred direction (it is *isotropic*), the angle is
    uniform, $\theta \sim \mathrm{Uniform}[0, 2\pi)$. Each value of $c$ comes from two angles ($\pm\theta$) and
    $|dc/d\theta| = |\sin\theta| = \sqrt{1-c^2}$, so the density of $c$ is the **arcsine density**

    $$p_{\mathrm{iso}}(c) \;=\; 2\cdot\frac{1}{2\pi}\cdot\frac{1}{\sqrt{1-c^2}} \;=\; \frac{1}{\pi\sqrt{1-c^2}}, \qquad -1<c<1 .$$

    It diverges at $c=\pm 1$: a randomly oriented vector spends more of its rotation nearly parallel to an axis than
    across it. **Random motion therefore piles up at both $-1$ and $+1$.** This is why raw cosine histograms show
    peaks at $\pm1$ even without any chemotaxis, and it explains the earlier "early −1 peak".

    **Tail probability (Fig. 2).** The chance of moving within an angle $\arccos a$ of the source direction, on
    either side, is

    $$P_{\mathrm{iso}}(c<-a) \;=\; P_{\mathrm{iso}}(c>+a) \;=\; \frac{\arccos a}{\pi}.$$

    For $a = 0.95$: $\arccos 0.95 = 0.3176\ \mathrm{rad} = 18.2^\circ$, a window of $2\times18.2^\circ = 36.4^\circ$
    out of $360^\circ$, so **$P = 0.101$**. Fig. 2 plots the observed $f_-(t)=P(c<-0.95)$ and
    $f_+(t)=P(c>+0.95)$ per time bin against this value:

    * $f_- \approx f_+ \approx 0.101$: no directional bias (random motion);
    * **$f_- > 0.101 > f_+$: biased motion toward the source = chemotaxis.**

    **Bin probability and the ratio (Figs. 4, 5).** Under isotropy, a cosine bin $[c_1, c_2]$ holds the fraction

    $$q_{\mathrm{iso}}[c_1, c_2] \;=\; \frac{\arccos c_1 - \arccos c_2}{\pi}.$$

    With $n_{t,j}$ samples in time bin $t$ and cosine bin $j$, and $N_t$ samples in time bin $t$, the plotted ratio
    is

    $$R_{t,j} \;=\; \frac{n_{t,j}/N_t}{q_{\mathrm{iso}}[c_j, c_{j+1}]},$$

    so $R=1$ is random motion. Fig. 4 shows $\log_2 R$ (white = random, red = excess, blue = deficit) and Fig. 5
    shows $R$ as a surface. Dividing by $q_{\mathrm{iso}}$ removes the arcsine pile-up, so only departures from
    randomness remain.

    **Mean cosine (Fig. 1).** Under isotropy $\langle c\rangle = \int_{-1}^{1} c\,p_{\mathrm{iso}}(c)\,dc = 0$. A
    negative mean cosine is net motion toward the source; $-\langle\cos\theta\rangle$ plays the role of a
    chemotaxis index.

    **Caveats.** (i) $\hat{\mathbf{w}}$ is fixed for the whole movie, while the real wave direction rotates.
    (ii) The baseline assumes a continuous angle. Per-edge steps of a few pixels prefer the pixel axes slightly
    (Fig. 13: per-edge $P(|c|>0.95) \approx 0.095$ instead of 0.101). At $\Delta t = 5$ frames, directions are
    isotropic within about ±10%.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Mean cosine vs time

    Choose trackers to compare (the static export shows the default selection):
    """)


@app.cell(hide_code=True)
def _(T, mo):
    tracker_select = mo.ui.multiselect(
        options={t.label: k for k, t in T.items()},
        value=[t.label for t in T.values() if t.default],
        label="Trackers",
        full_width=True,
    )
    tracker_select
    return (tracker_select,)


@app.cell(hide_code=True)
def _(DATA, mo, pr, show, tracker_select):
    _keys = [k for k in pr.TRACKERS if k in set(tracker_select.value)]
    show(pr.fig_mean_cosine(DATA, trackers=_keys)) if _keys else mo.md("*Select at least one tracker.*")


@app.cell(hide_code=True)
def _(MC, T, md_table, mo, num):
    _rows = []
    for _k, _m in MC.items():
        _e, _d = _m["edge"], _m["dt5"]
        _rows.append([
            T[_k].label,
            f"{num(_e['min_mean_cos'])} ({_e['min_bin_start_frame']}; n = {_e['n_in_min_bin']:,})",
            f"{num(_d['min_mean_cos'])} ({_d['min_bin_start_frame']}; n = {_d['n_in_min_bin']:,})",
            num(_d["mean_cos_0_700"], 3), num(_d["mean_cos_750_1600"], 3), num(_d["mean_cos_1600_4000"], 3),
        ])
    _table = md_table(["tracker", "min mean cos, per edge (bin start; samples)",
                       "min mean cos, Δt = 5 (bin start; samples)", "mean cos 0–700 (Δt = 5)",
                       "mean cos 750–1600 (Δt = 5)", "mean cos 1600–4000 (Δt = 5)"], _rows)
    mo.md(
        f"""
    **Figure 1.** Mean of cos θ = v̂ · ŵ in 50-frame bins (12.5 min) versus movie frame. **Top:** per-edge
    velocities. **Middle:** velocities over Δt = 5 frames along linear tracklets. **Bottom:** number of
    non-zero Δt = 5 samples per bin (log scale); the dashed grey line marks 30 samples, below which a bin is not
    drawn in the upper panels. **Colours:** one per tracker (legend). The TrackMate replica uses TrackMate's hue
    with a dashed line and lies almost on top of the reference. **Shaded bands:** ±2 SEM, drawn only for
    cluster-level trackers. The SEM treats samples as independent, so it is optimistic: samples of one track are
    correlated, especially under the 51-frame smoothing. **Orange background:** chemotactic episode, frames
    750–1600. **Black line:** cos θ = 0 (no net alignment). Negative values mean net motion toward the top-right
    cAMP source.

    {_table}

    *Window means are sample-weighted over all bins; minima use only bins with ≥ 30 samples.*

    **Interpretation.** All trackers agree on the timing of the episode: the mean cosine leaves zero at about
    frame 750 and is back near zero by frame 1600–1800. Before frame 700 every tracker with enough samples
    averages to |mean cos| ≤ 0.006 at Δt = 5. The exception is two-level clusters ≥ 1000 px²: their
    {num(MC["2L1000_clusters"]["dt5"]["mean_cos_0_700"])} comes from only 28 samples and is meaningless.

    The depth and timing of the minimum depend on the object level:

    * The cell-level trackers (A, B, two-level cells) bottom out at frame 1000 at about −0.36 per edge and
      −0.41 at Δt = 5. They are almost indistinguishable until frame ~1600 because they track the same LoG
      spots outside large clusters.
    * Cluster-level objects bottom out later (frames 1150–1350) and deeper: −0.60 for TrackMate, −0.74 for
      two-level clusters ≥ 300 px², −0.83 for ≥ 1000 px² (only 153 samples in that bin).
    * In frames 800–1000, cells are *more* aligned than TrackMate's spots: −0.25 to −0.34 per edge, against
      −0.12 to −0.22. Cell alignment then fades, while aggregate centroids keep moving toward the source until
      about frame 1500.

    Δt = 5 deepens every dip (TrackMate {num(MC["trackmate"]["edge"]["min_mean_cos"])} →
    {num(MC["trackmate"]["dt5"]["min_mean_cos"])}) because it averages out sub-pixel jitter; it does not move the
    timing. The replica reproduces TrackMate to within 0.002 in every minimum and window mean. Late in the movie
    (frames ≳ 2000) the cluster-level curves fluctuate by ±0.2–0.4 around zero; with only a few hundred samples
    per bin and correlated samples, these swings are not evidence of chemotaxis or anti-chemotaxis.
    """
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. The early "−1 peak": distributions of cos θ

    The 3D time × cosine histograms of edge-features-2/3 show a peak at cos θ = −1 at the very start of the movie.
    The figures in this section test whether it is a real early chemotactic signal.
    """)


@app.cell(hide_code=True)
def _(DATA, pr, show):
    show(pr.fig_extremes(DATA))


@app.cell(hide_code=True)
def _(S, T, md_table, mo, num):
    _rows = []
    for _k in ["trackmate", "replica", "A", "B", "2L300_cells", "2L300_clusters", "2L1000_clusters"]:
        _e, _d = S[_k]["edge"]["early_0_300"], S[_k]["dt5"]["early_0_300"]
        _rows.append([T[_k].label, f"{num(_d['p_cos_lt_m095'], 3)} / {num(_d['p_cos_gt_095'], 3)}",
                      f"{_d['n_nonzero']:,}", f"{num(_e['p_cos_lt_m095'], 3)} / {num(_e['p_cos_gt_095'], 3)}",
                      f"{_e['n_nonzero']:,}"])
    _table = md_table(["tracker (frames 0–300)", "P(cos < −0.95) / P(cos > +0.95), Δt = 5", "n (Δt = 5)",
                       "same, per edge", "n (per edge)"], _rows)
    mo.md(
        f"""
    **Figure 2.** Fraction of velocity samples per 50-frame bin with cos θ < −0.95 (**blue**, toward the source)
    and cos θ > +0.95 (**red**, with the wave), one panel per tracker; horizontal axis = movie frame (15 s each). **Solid lines:** Δt = 5 frames;
    **dotted lines:** per edge. **Dashed black line:** the isotropic value arccos(0.95)/π = 0.101. **Orange
    background:** frames 750–1600. Bins with fewer than 30 samples are not drawn (two-level clusters ≥ 1000 px²
    have almost no samples before frame ~1250).

    {_table}

    **Interpretation.** If the early "−1 peak" were chemotaxis, the blue curve would rise above 0.101 at early
    times and the red one would fall below it. Neither happens. Before frame ~750, both fractions sit at the
    isotropic value for every tracker with enough samples. Per bin at Δt = 5, P(cos < −0.95) ranges over
    0.089–0.104 for TrackMate and 0.096–0.112 for the cell-level trackers.

    The asymmetry appears only in the episode. P(cos < −0.95) peaks at:

    * 0.23 for the cell-level trackers (bin starting at frame 1100);
    * 0.31–0.32 for TrackMate and the replica (frame 1300);
    * 0.42 for two-level clusters ≥ 300 px² (frame 1100);
    * 0.54 for clusters ≥ 1000 px² (frame 1350, about 150 samples).

    Meanwhile P(cos > +0.95) falls to 0.04 (cells), 0.02 (TrackMate) and ≤ 0.01 (clusters).

    Two cases are noisy for sampling reasons rather than physics:

    * Two-level clusters ≥ 300 px² scatter between 0.02 and 0.20 before frame 700, with only 3.3k Δt = 5
      samples in frames 0–300.
    * The ≥ 1000 px² entry in the table (28 samples) carries no information.
    """
    )


@app.cell(hide_code=True)
def _(DATA, pr, show):
    show(pr.fig_hist2d(DATA))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Figure 3.** Two-dimensional histogram of time (50-frame columns) × cos θ (0.05-wide rows),
    **column-normalised**: each column is a probability density over cos θ that integrates to 1. **Rows:**
    trackers. **Left column:** per-edge velocities; **right column:** Δt = 5 frames. **Colour:** density on a
    **log scale** from 0.1 (white) to 4 (dark blue). For isotropic directions the density is 1/(π√(1 − c²)):
    0.32 at cos θ = 0 and about 2.0 in the outermost bins. White cells have density ≤ 0.1, including empty bins.
    **Hatched:** columns with fewer than 30 samples.

    **Interpretation.** This is a column-normalised version of the notebook's time × cosine histogram. The dark
    bands at cos θ = ±1 are present in every column at all times. They are the arcsine edges of an isotropic
    distribution, not a signal; this is why a raw histogram shows a "peak at −1" at t ≈ 0. Only in frames
    ~750–1600 does the −1 edge darken further while the +1 side and the middle lighten, which is the chemotactic
    episode. Per-edge and Δt = 5 show the same picture; Δt = 5 is sharper because sub-pixel jitter is averaged
    out. The cluster-level rows are grainy because they have far fewer samples per column: after frame 1700 the
    median is about 550 for TrackMate and 250 for two-level clusters ≥ 300 px², against about 12,600 for A.
    """)


@app.cell(hide_code=True)
def _(DATA, pr, show):
    show(pr.fig_ratio(DATA))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Figure 4.** Departure from isotropy: log₂(observed fraction ÷ isotropic fraction) for each (time, cos θ)
    bin, Δt = 5 frames, one row per tracker. The isotropic fraction of a bin [a, b] is
    (arccos a − arccos b)/π, so dividing by it removes the arcsine edges. **Colour:** red = excess over
    isotropic, blue = deficit, light grey ≈ isotropic. The scale is clipped at ±1.5 (a factor of 2.8). Empty
    bins are set to 0.5 counts so that they show as a deep-blue deficit. **Hatched:** columns with fewer than
    30 samples.

    **Interpretation.** With the arcsine shape divided out, frames 0–750 are flat for every tracker with enough
    samples: there is no early excess at cos θ → −1. From frame ~800 to ~1600 every tracker shows the same
    structure: a red band at cos θ → −1 (toward the source) and a blue deficit over cos θ > 0. The pattern fades
    after ~1700. The cluster-level rows (TrackMate, replica, two-level clusters) are speckled at late times and
    for the ≥ 300 px² clusters at early times. This is sampling noise, with a few hundred samples per column,
    not structure.
    """)


@app.cell(hide_code=True)
def _(DATA, pr, show):
    show(pr.fig_surface(DATA))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Figure 5.** The same observed ÷ isotropic ratio as a 3D surface, at coarser 100-frame × 0.1 bins (Δt = 5
    frames), for six trackers. **Height:** the ratio (1 = isotropic), clipped at 3.5. **Colour:** log₂ of the
    ratio on the same blue–grey–red scale as Fig. 4 (blue < 1, red > 1). **Flat grey area at height 0:** time
    bins with fewer than 30 samples (only two-level clusters ≥ 1000 px², before frame ~1250). The surface uses
    its own `indexing="ij"` mesh with a shape check. **Viewpoint:** movie frame runs from 0 (right) to 4000 (front left); cos θ = −1 (toward the source) is at the back and +1 at the front. It does not use `analysis/utils.plot_3d_distribution`, whose
    surface mode transposed time and cosine before 2026-10-15.

    **Interpretation.** This view is for comparison with the 3D plots in edge-features-3. For every tracker a
    ridge at cos θ = −1 rises in frames ~800–1600 and a trough lies over cos θ > 0 in the same frames; elsewhere
    the cell-level surfaces are flat near 1. The cluster-level surfaces are much rougher because of the small
    samples. Fig. 4 carries the same information in a form that is easier to read quantitatively.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Mean-squared displacement
    """)


@app.cell(hide_code=True)
def _(DATA, pr, show):
    show(pr.fig_msd_track_relative(DATA))


@app.cell(hide_code=True)
def _(K, T, md_table, mo, num):
    _a = K["msd_track_relative_alpha"]
    _table = md_table(["tracker", "α, 2–10 frames (0.5–2.5 min)", "α, 50–250 frames (12.5–62.5 min)"],
                      [[T[k].label, num(v["short"]), num(v["long"])] for k, v in _a.items()])
    mo.md(
        f"""
    **Figure 6.** **Left:** track-relative MSD, ⟨|r(t) − r(start)|²⟩, averaged over the linear tracklets still
    alive at time t after their start (the convention of edge-features-3). Only lags with ≥ 50 tracklets are
    drawn. **Colours:** trackers. **Legend:** MSD exponent α = d log MSD / d log t, fitted by least squares over
    2–10 frames / 50–250 frames. **Grey vertical bands:** the two fit ranges. **Grey guides:** dashed α = 1 and
    dash-dot α = 2, with arbitrary prefactors. **Dotted vertical line:** the 51-frame (12.75 min) smoothing
    window of the movie rendering. **Right:** number of tracklets contributing at each lag; the dashed line is
    the 50-tracklet cut-off.

    {_table}

    **Interpretation.** This estimator mixes tracklets of different ages and movie phases, so read it
    qualitatively.

    * At every lag, cluster-level objects (TrackMate, two-level clusters) are displaced more than the cell-level
      trackers. The three cell-level trackers agree closely.
    * TrackMate's short-lag α (0.83) is lowered by a large first step after tracklet birth. Its lag-1
      track-relative MSD is 8.2 µm², against 2.4 µm² for the time-averaged MSD.
    * The long-lag values rest on the few long-lived tracklets (right panel). For two-level clusters ≥ 1000 px²
      fewer than 50 tracklets survive past about 6 min, so no long-lag α is given.

    Fig. 7 separates the movie phases and is the better comparison.
    """
    )


@app.cell(hide_code=True)
def _(DATA, pr, show):
    show(pr.fig_msd_windows(DATA))


@app.cell(hide_code=True)
def _(K, T, md_table, mo, num):
    _a = K["msd_time_averaged_alpha"]
    _rows = []
    for _k, _v in _a.items():
        _rows.append([T[_k].label] + [f"{num(_v[w]['short'])} / {num(_v[w]['long'])}" for w in
                                      ["0-700", "750-1600", "1600-4000"]] +
                     [" / ".join(num(_v[w]["msd_um2_at_lag50"], 0) for w in ["0-700", "750-1600", "1600-4000"])])
    _table = md_table(["tracker", "α short / long, 0–700", "α short / long, 750–1600", "α short / long, 1600–4000",
                       "MSD at τ = 50 frames (µm²), 0–700 / 750–1600 / 1600–4000"], _rows)
    mo.md(
        f"""
    **Figure 7.** Time-averaged lag MSD in three movie phases (panels). It averages all pairs of spots on the
    same linear tracklet separated by exactly τ, with **both ends inside the phase**, over 48 log-spaced lags from
    1 to 2000 frames. Lags with fewer than 20 distinct tracklets are not drawn. **Colours:** trackers (markers =
    evaluated lags). **Legend:** α fitted over 2–10 / 50–250 frames (grey bands). **Grey guides:** dashed α = 1,
    dash-dot α = 2.

    {_table}

    **Interpretation.** All trackers agree qualitatively:

    * **Long lags.** Motion is strongly superdiffusive in the episode: α ≈ 1.4 for the cell-level trackers,
      1.74–1.76 for TrackMate and the replica, and 1.80 for two-level clusters ≥ 300 px². Before and after the
      episode it is near-diffusive or subdiffusive: long-lag α 0.55–1.07 for cells and TrackMate.
    * **Magnitude.** At τ = 50 frames (12.5 min), cluster-level objects are displaced 2–7× more than cells,
      e.g. 1074 vs 186–215 µm² in the episode for two-level clusters ≥ 300 px² vs cells.
    * **Short lags.** Every LoG tracker has α ≈ 1.35–1.43 in every phase. This is what the 51-frame smoothing
      predicts: smoothed positions look ballistic over a few frames. TrackMate's polygon centroids give 1.07–1.33
      here instead, because zero-length steps and pixel-quantised jumps add a noise floor.

    Early two-level ≥ 300 px² values describe transient blobs in the cell carpet (see caveats).
    """
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Nearest-neighbour distances
    """)


@app.cell(hide_code=True)
def _(DATA, pr, show):
    show(pr.fig_nn_clusters(DATA))


@app.cell(hide_code=True)
def _(K, md_table, mo, num):
    _lab = {"trackmate:all": "TrackMate, all spots (notebook definition)",
            "trackmate:area>=1000": "TrackMate, spots ≥ 1000 px²", "B:area>=1000": "B, objects ≥ 1000 px²",
            "2L300_clusters:all": "Two-level clusters ≥ 300 px²", "2L1000_clusters:all": "Two-level clusters ≥ 1000 px²"}
    _rows = [[_lab[k]] + [num(v[f"median_of_frames_{w}"], 0) for w in ["0_700", "750_1600", "1600_4000", "3500_4000"]]
             for k, v in K["nn_cluster_um"].items()]
    _table = md_table(["object set", "frames 0–700", "750–1600", "1600–4000", "3500–4000"], _rows)
    mo.md(
        f"""
    **Figure 8.** Cluster-level nearest-neighbour (NN) distance. **Top:** for each frame, the median over objects
    of the distance to the nearest other object of the same set (µm, log scale), then a 25-frame rolling mean.
    **Bottom:** number of objects in the set per frame (25-frame rolling mean, log scale). **Line styles:**
    dotted blue = all TrackMate spots, the notebook's definition of a "cluster"; solid blue = TrackMate spots
    ≥ 1000 px²; teal = B's objects ≥ 1000 px²; pink = two-level clusters ≥ 300 px²; dashed purple = two-level
    clusters ≥ 1000 px². The last three ≥ 1000 px² curves lie on top of each other. **Orange background:**
    frames 750–1600. Curves are missing where a set has fewer than two objects per frame. The notebook plotted
    the mean; the median is used here because the distributions are skewed.

    Median over frames of the per-frame median NN distance (µm):

    {_table}

    **Interpretation.** The answer depends on what counts as a cluster.

    * **All TrackMate spots.** This curve grows smoothly from about 56 µm to about 300 µm. It mostly measures how
      the carpet of bright cells thins out.
    * **Aggregates ≥ 1000 px².** These are the same threshold-99 regions in TrackMate, B and the two-level
      tracker, which is why three curves coincide. They exist from frame ~1250 and sit mostly 300–500 µm apart. From
      frame ~2400 exactly four remain, about 640–650 µm apart.
    * **Two-level clusters ≥ 300 px².** These add medium aggregates. Their count peaks at about 55 near frame
      1330, and their NN distance is lowest (about 160 µm) around frame 1150.

    Before frame ~750 the ≥ 300 px² objects are flickering blobs in the cell carpet (2–20 per frame), so that
    part of the pink curve is not a cluster spacing.
    """
    )


@app.cell(hide_code=True)
def _(DATA, pr, show):
    show(pr.fig_nn_cells(DATA))


@app.cell(hide_code=True)
def _(K, md_table, mo, num):
    _lab = {"A:all": "A, all LoG spots", "B:log_cells": "B, LoG spots (< 1000 px²)",
            "2L300_cells:all": "Two-level cells (A300)", "2L1000_cells:all": "Two-level cells (A1000)"}
    _rows = [[_lab[k]] + [num(v[f"median_of_frames_{w}"], 0) for w in ["0_700", "750_1600", "1600_4000", "3500_4000"]]
             for k, v in K["nn_cell_um"].items()]
    _table = md_table(["object set", "frames 0–700", "750–1600", "1600–4000", "3500–4000"], _rows)
    mo.md(
        f"""
    **Figure 9.** Cell-level NN spacing: the same statistic as Fig. 8 for cell-level objects. **Colours:** orange
    = A (all LoG spots, including dots inside clusters); teal = B's LoG spots; green = two-level cells outside
    clusters ≥ 300 px²; dashed red = two-level cells outside clusters ≥ 1000 px² (almost identical to B).
    **Bottom:** number of cell spots per frame (linear scale). This is a different quantity from Fig. 8.

    Median over frames of the per-frame median NN distance (µm):

    {_table}

    **Interpretation.** Free-cell spacing stays near 30 µm through the episode and below about 40 µm until frame
    ~2000, even though the number of free cells falls about 4× over frames 900–1600 (two-level A300: about 1820
    → 470 per frame). The cells collect into streams rather than spreading out. Late in the movie the few
    remaining free cells are much sparser: medians of 65–102 µm over frames 3500–4000 for B and the two-level
    cells. A's spacing never grows (about 28 µm late) because it keeps placing
    dots on the texture inside aggregates. A's late cell-level statistics are therefore not free-cell
    statistics.
    """
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Object counts, speeds and stationary edges
    """)


@app.cell(hide_code=True)
def _(DATA, pr, show):
    show(pr.fig_counts(DATA))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Figure 10.** Objects per frame in each tracker's output (11-frame rolling mean, log scale). For TrackMate
    and the replica, only spots that appear in at least one edge are counted. **Colours:** trackers (legend).
    **Dotted teal:** B's ≥ 1000 px² objects alone; they coincide with two-level clusters ≥ 1000 px². **Orange
    background:** frames 750–1600.

    **Interpretation.** Early on (frames 0–100), the cell-level trackers report about 1900–2000 objects per frame
    against about 500 for TrackMate, about 4× more. By frames 3900–4000 it is about 200 for A, 40–50 for B and
    two-level cells, and about 9 for TrackMate. A's late excess (about 20× TrackMate) is mostly texture dots
    inside aggregates. The ≥ 1000 px² aggregates peak at about 13 per frame near frame 1760 and are exactly 4
    from frame ~2400 on. Two-level clusters ≥ 300 px² peak at about 55 near frame 1330.
    """)


@app.cell(hide_code=True)
def _(DATA, pr, show):
    show(pr.fig_speed(DATA))


@app.cell(hide_code=True)
def _(K, T, md_table, mo, num):
    _v = K["median_speed_um_min_dt5_nonzero"]
    _rows = [[T[k].label] + [num(_v[k].get(w), 2) for w in ["0-700", "750-1600", "1600-4000"]] for k in _v]
    _table = md_table(["tracker", "frames 0–700", "750–1600", "1600–4000"], _rows)
    mo.md(
        f"""
    **Figure 11.** Distribution of non-zero speeds over Δt = 5 frames (µm/min, log axis), as a density per
    log₁₀(speed), in the three movie phases (panels). **Colours:** trackers. A tracker with fewer than 300
    samples in a phase is omitted from that panel (two-level clusters ≥ 1000 px² in frames 0–700 have 22).

    Median non-zero Δt = 5 speed (µm/min):

    {_table}

    **Interpretation.** These are speeds of ~13-minute-averaged positions, not instantaneous cell speeds.

    * **Episode.** Cluster centroids move about 2.3–3.6× faster than single cells: 2.10 and 3.05 µm/min for two-level
      clusters ≥ 300 / ≥ 1000 px², against 0.84–0.90 for the cell-level trackers, with TrackMate at 1.45 in
      between. Accretion and shape change move a cluster centroid without any cell moving that fast, so cluster
      "velocities" are not cell velocities.
    * **Frames 1600–4000.** The distributions overlap: cells peak near 1 µm/min, and clusters are broader.
    """
    )


@app.cell(hide_code=True)
def _(DATA, pr, show):
    show(pr.fig_stationary(DATA))


@app.cell(hide_code=True)
def _(K, mo):
    _z = K["frac_zero_length_edges"]
    mo.md(
        f"""
    **Figure 12.** **Top:** percentage of per-edge displacements that are exactly zero, per 50-frame bin.
    **Bottom:** median speed over Δt = 5 frames, *including* zeros (µm/min, log scale), in bins with ≥ 30
    samples. **Colours:** trackers. **Orange background:** frames 750–1600.

    **Interpretation.** TrackMate's polygon centroids are exactly static on
    {100 * _z["trackmate"]:.1f}% of all edges: 37–49% per bin before frame 700, down to 14% in the episode, and
    30–47% after frame ~2800. The LoG-based trackers, with sub-pixel spot positions, are almost never exactly
    static (A {100 * _z["A"]:.2f}%, B {100 * _z["B"]:.2f}%, two-level cells {100 * _z["2L300_cells"]:.2f}%).

    The two-level clusters' zero-length share rises after frame ~2800 (up to 25–30% per bin) as the final
    aggregates sit still. Median speed peaks in frames ~1300–2100 for every tracker, just after the alignment
    minimum.

    The zero-length steps matter for the analysis: they carry no direction and are excluded from the cosine. They
    also add a noise floor to TrackMate's short-lag MSD.
    """
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Early displacement directions (lattice check)
    """)


@app.cell(hide_code=True)
def _(DATA, pr, show):
    show(pr.fig_angles(DATA))


@app.cell(hide_code=True)
def _(S, mo, num):
    _a = S["A"]["edge"]["early_0_300"]
    mo.md(
        f"""
    **Figure 13.** Histogram of displacement directions in frames 0–300 (5° bins; math convention: 0° = right,
    90° = up), normalised by the mean count so that 1 = isotropic. **Left:** per edge; **right:** Δt = 5 frames.
    **Colours:** trackers. A, B and two-level cells overlap almost perfectly because they track the same LoG
    spots early on. **Dashed grey verticals:** the direction of wave travel (−151°) and the direction toward the
    source (+29°). Two-level cluster trackers are omitted because they have too few early samples.

    **Interpretation.** This is a pixel-lattice check for the early-cosine question.

    * **Per-edge LoG steps** prefer the pixel axes (0°, ±90°, 180°: up to +20%) and avoid the diagonals (down to
      −16%).
    * **The wave axis falls near a dip.** Per-edge LoG trackers therefore show slightly fewer extreme cosines
      than isotropic: for A, P(cos < −0.95) / P(cos > +0.95) = {num(_a["p_cos_lt_m095"], 3)} /
      {num(_a["p_cos_gt_095"], 3)}, against 0.101.
    * **At Δt = 5** the LoG trackers' anisotropy shrinks to within about ±10%.
    * **TrackMate's directions** are irregular (−13% to +22% per edge), with a spike at +90°, and show no
      preference along the wave axis.
    * **No direction toward the source is preferred early.** The anisotropy is harmless for the wave axis, but any
      analysis along the x/y axes should use Δt ≥ 5.
    """
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7. Where the trackers disagree

    1. **Timing and depth of the alignment minimum.** Cell-level trackers align most strongly at frame ~1000.
       Cluster-level objects do so at frames 1150–1350, and more strongly (−0.6 to −0.8 vs −0.4 at Δt = 5).
    2. **TrackMate sits between cells and clusters.** Its spots mix bright single cells and aggregates, so its
       cosine, speed and MSD all fall between the cell-level and cluster-level curves.
    3. **Per-edge LoG directions have a pixel-lattice anisotropy** of about −16% to +20% (Fig. 13).
    4. **Cluster centroid speeds are about 2–3.5× cell speeds** in the episode (Fig. 11). This is a property of what a
       centroid measures, not a disagreement about cells.
    5. **The replica is not edge-identical to TrackMate at short MSD lags.** It has about 3.6k more linked spots
       (spots that TrackMate's export dropped). This adds short tracklets and lowers its lag-1 track-relative MSD
       (5.5 vs 8.2 µm²). Cosine minima and window means agree to within 0.002.
    6. **Two-level clusters are unusable before frame ~750.** Clusters ≥ 300 px² flicker in the early carpet.
       Objects ≥ 1000 px² barely exist before frame ~1250 (at most one per frame).

    ## Caveats

    * **Time convolution.** The rendering is about a 5 × 5 max filter plus a centred 51-frame box average.
      * Positions are low-pass filtered over ~13 min, so all velocities are ~13-minute averages.
      * Short-lag MSD exponents (< 51 frames) are shaped by the filter.
      * Many per-edge displacements are exactly zero for polygon-centroid detectors.
      * Δt = 5 removes jitter but cannot undo the smoothing. Instantaneous kinematics need the c1 channel or a
        less-smoothed rendering.
    * **No ground truth.** Agreement between trackers is the evidence. Accuracy on synthetic benchmarks is in
      experiments 07 and 10.
    * **A puts dots on cluster texture.** Its spots inside aggregates are texture bumps, not trustworthy cells.
      After frame ~1300, A's cell-level statistics mix free cells with in-cluster texture motion (Fig. 9).
    * **Two-level cells: tracks break often.** 76–89% of cell-track ends are "lost" (exp 10), so tracklets are
      short and the long-lag MSD rests on few, possibly biased, survivors.
    * **Mixed levels.** TrackMate and replica spots (any size ≥ 19 px²) and B (big objects plus LoG spots) mix
      levels. B's ≥ 1000 px² objects are < 1% of its spots, so B's kinematics are effectively cell-level.
    * **Fixed wave vector.** The wave direction rotates over the movie. A fixed ŵ understates alignment whenever
      the true wave direction differs from (−0.875, −0.485).
    * **Error bars.** SEMs assume independent samples. Edges of one track are strongly correlated, especially
      under the 51-frame smoothing. MSD α values are least-squares slopes without uncertainties.

    ## Reproducing this page

    * **Figures and tables.** Drawn live from `data/` (per-tracker derived tables, about 8 MB) by
      `plots_report.py`. That module duplicates the constants and colours of `compute.py` / `registry.py`;
      `python plots_report.py --check` verifies them on rappel and rewrites `figures_report/*.png`.
    * **Data.** `data/` itself was produced on rappel by `compute.py` from the raw tracker runs, which are not
      needed here. `data/key_numbers.json` holds the headline numbers and was written by `plots.py`.
    * **Originals.** `figures/` holds the original figures, with finding-style titles.
    * **To open:** `uvx marimo run --sandbox report.py` (needs only `uv`).
    """)


if __name__ == "__main__":
    app.run()
