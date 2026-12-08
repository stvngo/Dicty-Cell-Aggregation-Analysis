"""Static background texture for the synthetic benchmarks (shared by synth_eval.py and synth_veto.py).

Moved out of synth_eval.py: synth_veto.py imported it from there, and the import re-ran the whole synthetic
evaluation as a side effect (run 20261207-134249-synth_duplicate_from_import, identical to 20261207-130151-synth).
"""
import numpy as np
from scipy import ndimage as ndi


def static_texture(shape, std, seed=1, n_specks=300, speck_amp=40):
    rng = np.random.default_rng(seed); T, H, W = shape
    f = ndi.maximum_filter(rng.normal(0, 1, (H, W)).astype(np.float32), size=5); f = ndi.gaussian_filter(f, 1.0)
    f = (f - f.mean()) / f.std() * std
    ys, xs = rng.integers(0, H, n_specks), rng.integers(0, W, n_specks)
    sp = np.zeros((H, W), np.float32); sp[ys, xs] = speck_amp; sp = ndi.maximum_filter(ndi.gaussian_filter(sp, 1.2) * 6, size=3)
    return f + np.clip(sp, 0, speck_amp)
