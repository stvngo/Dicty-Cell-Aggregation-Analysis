import numpy as np
from dictytrack.detect import outline_polygon, poly_area_centroid, detect_frame


def test_square():
    m = np.zeros((5, 5), bool); m[1:3, 2:4] = True
    p = outline_polygon(m[1:3, 2:4])
    a, x, y = poly_area_centroid(p)
    assert a == 4 and (x, y) == (1.0, 1.0)


def test_area_equals_pixel_count_random_blobs():
    rng = np.random.default_rng(0)
    from scipy import ndimage as ndi
    for _ in range(50):
        img = ndi.gaussian_filter(rng.random((40, 40)), 2)
        lab, n = ndi.label(img > np.percentile(img, 70))
        for k in range(1, n + 1):
            comp = lab == k
            filled = ndi.binary_fill_holes(comp, structure=np.ones((3, 3)))  # 8-conn background
            a, x, y = poly_area_centroid(outline_polygon(comp))
            assert abs(a - filled.sum()) < 1e-9
            cy, cx = ndi.center_of_mass(filled)
            assert abs(x - (cx + 0.5)) < 1e-9 and abs(y - (cy + 0.5)) < 1e-9


def test_detect_frame_pixel_vs_polygon():
    img = np.zeros((20, 20), np.uint8); img[3:6, 4:9] = 200; img[12, 12] = 200
    a = detect_frame(img, 0, centroid="pixel")
    b = detect_frame(img, 0, centroid="polygon")
    assert len(a) == len(b) == 2
    assert np.allclose(a.POSITION_X + 0.5, b.POSITION_X)
