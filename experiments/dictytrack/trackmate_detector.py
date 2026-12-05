"""Line-by-line port of TrackMate's ThresholdDetector (2D, simplify contours = true).

Sources ported (TrackMate @ bce6e7c, ImageJ master, read 2026-12-05):
* fiji/plugin/trackmate/detection/MaskUtils.java: fromLabelingWithROIMap, maskToPolygons
  (itself ImageJ's ThresholdToSelection), Outline, simplify, douglasPeucker
* ij/gui/Roi.java: getInterpolatedPolygon(p, interval, smooth), lineCircleIntersection
* ij/gui/PolygonRoi.java: float constructor, finishPolygon, getPolygon (toIntR)
* fiji/plugin/trackmate/SpotRoi.java: centroid, signedArea, radius

Pipeline per frame: mask = img > threshold, 4-connected labels, outer outline polygon of
each label (integer pixel-corner coordinates), resample every 2 px along the outline,
Douglas-Peucker (eps 0.5), round to ints with ImageJ's float32 arithmetic, shift by -0.5
(pixel centres at integers), spot = polygon centroid, RADIUS = sqrt(area/pi).
QUALITY = ImageJ getStatistics().area of the simplified float polygon, i.e. the number
of pixels whose centre lies inside it.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

F32 = np.float32
SMOOTH_INTERVAL = 2.0
DP_EPS = 0.5


# ------------------------------------------------------------------ Outline
def _collinear(x1, y1, x2, y2, x3, y3):
    return (x2 - x1) * (y3 - y2) == (y2 - y1) * (x3 - x2)


class _Outline:
    __slots__ = ("xs", "ys")

    def __init__(self):
        self.xs: list[int] = []
        self.ys: list[int] = []

    def append(self, x, y):
        xs, ys = self.xs, self.ys
        if len(xs) >= 2 and _collinear(xs[-2], ys[-2], xs[-1], ys[-1], x, y):
            xs[-1] = x; ys[-1] = y
        else:
            xs.append(x); ys.append(y)

    def prepend(self, x, y):
        xs, ys = self.xs, self.ys
        if len(xs) >= 2 and _collinear(xs[1], ys[1], xs[0], ys[0], x, y):
            xs[0] = x; ys[0] = y
        else:
            xs.insert(0, x); ys.insert(0, y)

    def append_o(self, o):
        self.xs = self.xs + o.xs
        self.ys = self.ys + o.ys

    def prepend_o(self, o):
        self.xs = o.xs + self.xs
        self.ys = o.ys + self.ys

    def get_polygon(self):
        n = len(self.xs)
        X = self.xs + [0] * 4
        Y = self.ys + [0] * 4
        first, last = 0, n
        i = j = first + 1
        while i + 1 < last:
            if _collinear(X[j - 1], Y[j - 1], X[j], Y[j], X[j + 1], Y[j + 1]):
                last -= 1
                j += 1
                continue
            if i != j:
                X[i] = X[j]; Y[i] = Y[j]
            i += 1
            j += 1
        if _collinear(X[j - 1], Y[j - 1], X[j], Y[j], X[first], Y[first]):
            last -= 1
        else:
            X[i] = X[j]; Y[i] = Y[j]
        if last - first > 2 and _collinear(X[last - 1], Y[last - 1], X[first], Y[first], X[first + 1], Y[first + 1]):
            first += 1
        return X[first:last], Y[first:last]


def mask_to_polygons(mask: np.ndarray):
    """ImageJ ThresholdToSelection as adapted in TrackMate (holes ignored).
    mask is indexed [y, x]. Returns list of (xs, ys) integer corner-coordinate lists."""
    h, w = mask.shape
    M = mask.tolist()
    polygons = []
    prevRow = [False] * (w + 2)
    thisRow = [False] * (w + 2)
    outline: list = [None] * (w + 1)
    for y in range(h + 1):
        prevRow, thisRow = thisRow, prevRow
        xALRC = -1
        oALRC = None
        thisRow[1] = M[y][0] if y < h else False
        for x in range(w + 1):
            if y < h and x < w - 1:
                thisRow[x + 2] = M[y][x + 1]
            elif x < w - 1:
                thisRow[x + 2] = False
            if thisRow[x + 1]:
                if not prevRow[x + 1]:
                    if outline[x] is None:
                        if outline[x + 1] is None:
                            o = _Outline()
                            outline[x + 1] = outline[x] = o
                            o.append(x + 1, y)
                            o.append(x, y)
                        else:
                            outline[x] = outline[x + 1]
                            outline[x + 1] = None
                            outline[x].append(x, y)
                    elif outline[x + 1] is None:
                        if x == xALRC:
                            outline[x + 1] = outline[x]
                            outline[x] = oALRC
                            outline[x].append(x, y)
                            outline[x + 1].prepend(x + 1, y)
                        else:
                            outline[x + 1] = outline[x]
                            outline[x] = None
                            outline[x + 1].prepend(x + 1, y)
                    elif outline[x + 1] is outline[x]:
                        if x < w - 1 and y < h and x != xALRC and not thisRow[x + 2] and prevRow[x + 2]:
                            outline[x] = None
                            outline[x + 1].prepend(x + 1, y)
                            xALRC = x + 1
                            oALRC = outline[x + 1]
                        else:
                            outline[x + 1] = None  # hole closed (ignored)
                            outline[x] = oALRC if x == xALRC else None
                    else:
                        outline[x].prepend_o(outline[x + 1])
                        old = outline[x + 1]
                        for x1 in range(w + 1):
                            if x1 != x + 1 and outline[x1] is old:
                                outline[x1] = outline[x]
                                outline[x + 1] = None
                                outline[x] = oALRC if x == xALRC else None
                                break
                        if outline[x + 1] is not None:
                            raise RuntimeError("assertion failed")
                if not thisRow[x]:
                    if outline[x] is None:
                        raise RuntimeError("assertion failed")
                    outline[x].append(x, y + 1)
            else:
                if prevRow[x + 1]:
                    if outline[x] is None:
                        if outline[x + 1] is None:
                            o = _Outline()
                            outline[x] = outline[x + 1] = o
                            o.append(x, y)
                            o.append(x + 1, y)
                        else:
                            outline[x] = outline[x + 1]
                            outline[x + 1] = None
                            outline[x].prepend(x, y)
                    elif outline[x + 1] is None:
                        if x == xALRC:
                            outline[x + 1] = outline[x]
                            outline[x] = oALRC
                            outline[x].prepend(x, y)
                            outline[x + 1].append(x + 1, y)
                        else:
                            outline[x + 1] = outline[x]
                            outline[x] = None
                            outline[x + 1].append(x + 1, y)
                    elif outline[x + 1] is outline[x]:
                        if x < w - 1 and y < h and x != xALRC and thisRow[x + 2] and not prevRow[x + 2]:
                            outline[x] = None
                            outline[x + 1].append(x + 1, y)
                            xALRC = x + 1
                            oALRC = outline[x + 1]
                        else:
                            polygons.append(outline[x].get_polygon())
                            outline[x + 1] = None
                            outline[x] = oALRC if x == xALRC else None
                    else:
                        if x < w - 1 and y < h and x != xALRC and thisRow[x + 2] and not prevRow[x + 2]:
                            outline[x].append(x + 1, y)
                            outline[x + 1].prepend(x + 1, y)
                            xALRC = x + 1
                            oALRC = outline[x]
                            outline[x] = None
                        else:
                            outline[x].append_o(outline[x + 1])
                            old = outline[x + 1]
                            for x1 in range(w + 1):
                                if x1 != x + 1 and outline[x1] is old:
                                    outline[x1] = outline[x]
                                    outline[x + 1] = None
                                    outline[x] = oALRC if x == xALRC else None
                                    break
                            if outline[x + 1] is not None:
                                raise RuntimeError("assertion failed")
                if thisRow[x]:
                    if outline[x] is None:
                        raise RuntimeError("assertion failed")
                    outline[x].prepend(x, y + 1)
    return polygons


# ------------------------------------------------------------------ ImageJ geometry
def _line_circle_intersection(ax, ay, bx, by, cx, cy, rad):
    dxAC = cx - ax; dyAC = cy - ay
    lenAC = math.sqrt(dxAC * dxAC + dyAC * dyAC)
    dxAB = bx - ax; dyAB = by - ay
    xB2 = math.sqrt(dxAB * dxAB + dyAB * dyAB)
    phi1 = math.atan2(dyAB, dxAB)
    phi2 = math.atan2(dyAC, dxAC)
    phi3 = phi1 - phi2
    xC2 = lenAC * math.cos(phi3)
    yC2 = lenAC * math.sin(phi3)
    if abs(yC2) > rad:
        return None
    halfChord = math.sqrt(rad * rad - yC2 * yC2)
    sectOne = xC2 - halfChord
    sectTwo = xC2 + halfChord
    out = []
    if 0 <= sectOne <= xB2:
        out.append((math.cos(phi1) * sectOne + ax, math.sin(phi1) * sectOne + ay))
    if 0 <= sectTwo <= xB2:
        out.append((math.cos(phi1) * sectTwo + ax, math.sin(phi1) * sectTwo + ay))
    if halfChord == 0 and len(out) > 1:
        out = out[:1]
    return out[0] if out else None


def interpolated_polygon(xs, ys, interval=SMOOTH_INTERVAL):
    """Roi.getInterpolatedPolygon(p, interval, smooth) for a closed polygon, no adjust."""
    px = [float(F32(v)) for v in xs] + [float(F32(xs[0]))]
    py = [float(F32(v)) for v in ys] + [float(F32(ys[0]))]
    npoints = len(px)
    dx, dy = [px[0]], [py[0]]
    src = 0
    xA, yA = px[0], py[0]
    while src < npoints - 1:
        xC, yC = dx[-1], dy[-1]
        xB, yB = px[src + 1], py[src + 1]
        it = _line_circle_intersection(xA, yA, xB, yB, xC, yC, interval)
        if it is not None:
            xA, yA = it
            dx.append(xA); dy.append(yA)
        else:
            src += 1
            xA, yA = px[src], py[src]
    # closing point appended then removed again -> nothing to add
    return np.array(dx, dtype=F32), np.array(dy, dtype=F32)


def _dp(pts, s, e, eps, out):
    dmax = 0.0
    index = 0
    start, end = s, e - 1
    vx, vy = pts[start]
    wx, wy = pts[end]
    l2 = (vx - wx) ** 2 + (vy - wy) ** 2
    for i in range(start + 1, end):
        px, py = pts[i]
        if l2 == 0:
            d2 = (px - vx) ** 2 + (py - vy) ** 2
        else:
            t = ((px - vx) * (wx - vx) + (py - vy) * (wy - vy)) / l2
            if t < 0:
                d2 = (px - vx) ** 2 + (py - vy) ** 2
            elif t > 1:
                d2 = (px - wx) ** 2 + (py - wy) ** 2
            else:
                d2 = (px - (vx + t * (wx - vx))) ** 2 + (py - (vy + t * (wy - vy))) ** 2
        d = math.sqrt(d2)
        if d > dmax:
            index = i; dmax = d
    if dmax > eps:
        _dp(pts, s, index, eps, out)
        _dp(pts, index, e, eps, out)
    else:
        if end - start > 0:
            out.append(pts[start]); out.append(pts[end])
        else:
            out.append(pts[start])


def douglas_peucker(xs, ys, eps=DP_EPS):
    pts = list(zip(xs.astype(float).tolist(), ys.astype(float).tolist()))
    out: list = []
    _dp(pts, 0, len(pts), eps, out)
    a = np.array(out, dtype=float)
    return a[:, 0].astype(F32), a[:, 1].astype(F32)


def float_roi_int_polygon(fx, fy):
    """PolygonRoi(FloatPolygon) -> getPolygon(): float32 relative coords, toIntR, + int base."""
    bx, by = float(fx.min()), float(fy.min())
    relx = (fx - F32(bx)).astype(F32)
    rely = (fy - F32(by)).astype(F32)
    ix = np.floor(relx.astype(float) + 0.5).astype(int) + int(math.floor(bx))
    iy = np.floor(rely.astype(float) + 0.5).astype(int) + int(math.floor(by))
    return ix, iy


def signed_area(x, y):
    return (np.dot(x[:-1], y[1:]) - np.dot(x[1:], y[:-1]) + x[-1] * y[0] - x[0] * y[-1]) / 2.0


def centroid(x, y):
    a = signed_area(x, y)
    xs, ys = np.roll(x, -1), np.roll(y, -1)
    w = x * ys - xs * y
    return ((x + xs) * w).sum() / 6.0 / a, ((y + ys) * w).sum() / 6.0 / a


def float_polygon_pixel_count(fx, fy):
    """ImageJ mask of a sub-pixel polygon: pixels whose centre (i+.5, j+.5) is inside."""
    from matplotlib.path import Path
    x0, y0 = int(math.floor(fx.min())), int(math.floor(fy.min()))
    x1, y1 = int(math.ceil(fx.max())), int(math.ceil(fy.max()))
    gx, gy = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
    if gx.size == 0:
        return 0
    p = Path(np.c_[fx.astype(float), fy.astype(float)])
    return int(p.contains_points(np.c_[gx.ravel(), gy.ravel()]).sum())


# ------------------------------------------------------------------ detector
JAVA_SRC = __import__("pathlib").Path(__file__).with_name("java") / "ImageJSimplify.java"


def finalize_polygon(fx, fy):
    """Simplified float polygon -> (x, y, quality, area, radius, n_vertices) or None."""
    if len(fx) < 3:
        return None
    q = float_polygon_pixel_count(fx, fy)
    if q <= 0:
        return None
    ix, iy = float_roi_int_polygon(fx, fy)
    X = ix.astype(float) - 0.5
    Y = iy.astype(float) - 0.5
    a = signed_area(X, Y)
    if a == 0:
        return None
    cx, cy = centroid(X, Y)
    area = abs(a)
    return (cx, cy, q, area, math.sqrt(area / math.pi), len(X))


def spots_from_component(comp: np.ndarray, x_off: int, y_off: int, simplify: bool = True):
    """Python evaluation. Returns list of (row, outline) with row as in finalize_polygon + n_pixels."""
    out = []
    npix = int(comp.sum())
    for xs, ys in mask_to_polygons(comp):
        xs = [v + x_off for v in xs]
        ys = [v + y_off for v in ys]
        if simplify:
            ix_, iy_ = interpolated_polygon(xs, ys)
            fx, fy = douglas_peucker(ix_, iy_)
        else:
            fx, fy = np.array(xs, F32), np.array(ys, F32)
        r = finalize_polygon(fx, fy)
        out.append(((*r, npix) if r else None, (xs, ys)))
    return out


def detect_frame(img: np.ndarray, frame: int, threshold: float = 99.0, simplify: bool = True):
    """Returns (spots DataFrame, border outlines). Rows of components touching x=0 or y=0
    are flagged BORDER: their float geometry must be re-evaluated with Java Math to be
    bit-exact (see java/ImageJSimplify.java); `detect_movie` does that in one batch."""
    lab, n = ndi.label(img > threshold, structure=ndi.generate_binary_structure(2, 1))
    rows, border = [], []
    for k, sl in enumerate(ndi.find_objects(lab), start=1):
        if sl is None:
            continue
        comp = lab[sl] == k
        is_border = sl[1].start == 0 or sl[0].start == 0
        for pi, (r, (xs, ys)) in enumerate(spots_from_component(comp, sl[1].start, sl[0].start, simplify)):
            key = f"{frame}_{k}_{pi}"
            if is_border:
                border.append((key, xs, ys, int(comp.sum())))
            if r is not None:
                rows.append((frame, *r, is_border, key))
    df = pd.DataFrame(rows, columns=["FRAME", "POSITION_X", "POSITION_Y", "QUALITY", "AREA", "RADIUS",
                                     "N_VERTICES", "N_PIXELS", "BORDER", "KEY"])
    return df, border


def _detect_worker(args):
    img, frame, threshold, simplify = args
    return detect_frame(img, frame, threshold, simplify)


def java_simplify(outlines, workdir):
    """Run ImageJSimplify.java on [(key, xs, ys, npix)] -> {key: (fx, fy)}."""
    import subprocess
    from pathlib import Path
    workdir = Path(workdir); workdir.mkdir(parents=True, exist_ok=True)
    inp = workdir / "border_outlines.txt"
    with open(inp, "w") as fh:
        for key, xs, ys, _ in outlines:
            fh.write(f"{key} {len(xs)} " + " ".join(f"{a} {b}" for a, b in zip(xs, ys)) + "\n")
    with open(inp) as fi:
        res = subprocess.run(["java", str(JAVA_SRC)], stdin=fi, capture_output=True, text=True, check=True)
    out = {}
    for line in res.stdout.splitlines():
        t = line.split()
        m = int(t[1])
        v = np.array([np.float32(z) for z in t[2:2 + 2 * m]], dtype=F32)
        out[t[0]] = (v[0::2], v[1::2])
    return out


def detect_movie(movie, frame_pairs, threshold=99.0, simplify=True, n_jobs=16, java_border=True,
                 workdir="/tmp/dicty_detect") -> pd.DataFrame:
    """frame_pairs: iterable of (movie_index, output_frame)."""
    from concurrent.futures import ProcessPoolExecutor
    pairs = list(frame_pairs)
    with ProcessPoolExecutor(n_jobs) as ex:
        res = list(ex.map(_detect_worker, ((np.asarray(movie[m]), f, threshold, simplify) for m, f in pairs),
                          chunksize=8))
    df = pd.concat([r[0] for r in res], ignore_index=True)
    if java_border and simplify:
        outlines = [b for r in res for b in r[1]]
        if outlines:
            jv = java_simplify(outlines, workdir)
            npix = {k: n for k, _, _, n in outlines}
            fr = {k: int(k.split("_")[0]) for k in jv}
            new = []
            for k, (fx, fy) in jv.items():
                r = finalize_polygon(fx, fy)
                if r is not None:
                    new.append((fr[k], *r, npix[k], True, k))
            df = pd.concat([df[~df.BORDER], pd.DataFrame(new, columns=df.columns)], ignore_index=True)
            df = df.sort_values(["FRAME", "KEY"], kind="stable").reset_index(drop=True)
    df.insert(0, "ID", np.arange(len(df), dtype=np.int64))
    return df
