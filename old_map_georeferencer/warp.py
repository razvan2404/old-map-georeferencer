"""Bend a DEM into the scan's own pixel grid.

The georeferenced map (shift/scale/rotation only) explains most of the
geometry. What it can't explain (page fold, paper shrinkage, cartographic
errors) shows up as GCP residuals. A thin-plate spline through those
residuals gives, for every scan pixel, where that pixel really is. The DEM is
sampled there, so the relief lines up with the printed map while the scan
itself stays untouched.
"""

import math

import numpy as np


# ------------------------------------------------------------ thin-plate spline
def _u(d):
    with np.errstate(divide='ignore', invalid='ignore'):
        v = d * d * np.log(d)
    v[d == 0] = 0.0
    return v


class TPS:
    """2D thin-plate spline, vector valued. Coordinates are normalised internally."""

    def __init__(self, xy, values, smooth=0.0):
        xy = np.asarray(xy, float)
        values = np.asarray(values, float)
        self.n = len(xy)
        self.k = values.shape[1]
        self.zero = self.n < 3
        if self.zero:
            return
        self.c = xy.mean(axis=0)
        self.s = max(float(np.abs(xy - self.c).max()), 1.0)
        self.xy = (xy - self.c) / self.s
        n = self.n
        d = np.hypot(self.xy[:, None, 0] - self.xy[None, :, 0], self.xy[:, None, 1] - self.xy[None, :, 1])
        K = _u(d) + smooth * np.eye(n)
        P = np.hstack([np.ones((n, 1)), self.xy])
        L = np.zeros((n + 3, n + 3))
        L[:n, :n] = K
        L[:n, n:] = P
        L[n:, :n] = P.T
        rhs = np.zeros((n + 3, self.k))
        rhs[:n] = values
        sol = np.linalg.lstsq(L, rhs, rcond=None)[0]
        self.w, self.a = sol[:n], sol[n:]

    def __call__(self, pts, chunk=40000):
        pts = np.asarray(pts, float)
        if self.zero:
            return np.zeros((len(pts), self.k))
        out = np.empty((len(pts), self.k))
        for i in range(0, len(pts), chunk):
            p = (pts[i:i + chunk] - self.c) / self.s
            d = np.hypot(p[:, None, 0] - self.xy[None, :, 0], p[:, None, 1] - self.xy[None, :, 1])
            out[i:i + chunk] = _u(d) @ self.w + self.a[0] + p @ self.a[1:]
        return out


# ------------------------------------------------------------ geometry
def apply_gt(gt, col, row):
    return gt[0] + col * gt[1] + row * gt[2], gt[3] + col * gt[4] + row * gt[5]


def invert_gt(gt, x, y):
    det = gt[1] * gt[5] - gt[2] * gt[4]
    dx, dy = x - gt[0], y - gt[3]
    return (gt[5] * dx - gt[2] * dy) / det, (-gt[4] * dx + gt[1] * dy) / det


def displacement_field(gt, col, row, X, Y, smooth=0.0):
    """GCPs: observed scan pixel (col, row) and true map-CRS coordinates (X, Y).
    Returns the TPS of (observed - predicted) pixel offsets and the offsets."""
    pc, pr = invert_gt(gt, np.asarray(X, float), np.asarray(Y, float))
    d = np.column_stack([col - pc, row - pr])
    return TPS(np.column_stack([pc, pr]), d, smooth), d


def true_pixel(tps, p, iterations=4):
    """Printed pixel p -> undistorted pixel q with q + d(q) = p (fixed point)."""
    q = p - tps(p)
    for _ in range(iterations - 1):
        q = p - tps(q)
    return q


def coarse_grid(gt, tps, map_w, map_h, out_w, out_h, step=8):
    """True map coordinates on a coarse grid of output pixel centres."""
    f = map_w / float(out_w)
    nx = int(math.ceil((out_w - 1) / float(step))) + 1
    ny = int(math.ceil((out_h - 1) / float(step))) + 1
    jj, ii = np.meshgrid(np.arange(nx) * step, np.arange(ny) * step)
    p = np.column_stack([(jj.ravel() + 0.5) * f, (ii.ravel() + 0.5) * f])
    q = true_pixel(tps, p)
    X, Y = apply_gt(gt, q[:, 0], q[:, 1])
    return X.reshape(ny, nx), Y.reshape(ny, nx), step


def interp_rows(G, step, i0, i1, out_w):
    """Bilinear upsample of coarse grid G for output rows i0..i1-1."""
    ny, nx = G.shape
    fi = np.arange(i0, i1) / float(step)
    fj = np.arange(out_w) / float(step)
    r0 = np.clip(np.floor(fi).astype(int), 0, ny - 2)
    c0 = np.clip(np.floor(fj).astype(int), 0, nx - 2)
    wr = (fi - r0)[:, None]
    wc = (fj - c0)[None, :]
    g00 = G[r0][:, c0]
    g01 = G[r0][:, c0 + 1]
    g10 = G[r0 + 1][:, c0]
    g11 = G[r0 + 1][:, c0 + 1]
    return (g00 * (1 - wc) + g01 * wc) * (1 - wr) + (g10 * (1 - wc) + g11 * wc) * wr


def bilinear(arr, valid, gt, X, Y, nodata):
    """Sample a north-up raster at map coordinates, ignoring invalid cells."""
    c = (X - gt[0]) / gt[1] - 0.5
    r = (Y - gt[3]) / gt[5] - 0.5
    h, w = arr.shape
    c0 = np.floor(c).astype(np.int64)
    r0 = np.floor(r).astype(np.int64)
    wc = c - c0
    wr = r - r0
    num = np.zeros(X.shape)
    den = np.zeros(X.shape)
    for dr, dc, wt in ((0, 0, (1 - wr) * (1 - wc)), (0, 1, (1 - wr) * wc),
                       (1, 0, wr * (1 - wc)), (1, 1, wr * wc)):
        rr = r0 + dr
        cc = c0 + dc
        inside = (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
        rr = np.clip(rr, 0, h - 1)
        cc = np.clip(cc, 0, w - 1)
        ok = inside & valid[rr, cc]
        wt = np.where(ok, wt, 0.0)
        num += wt * np.where(ok, arr[rr, cc], 0.0)
        den += wt
    out = np.full(X.shape, nodata, dtype=np.float64)
    m = den > 1e-9
    out[m] = num[m] / den[m]
    return out


def dem_window(box, out_w, out_h, native=None, limit=80e6):
    """Part of the DEM to read: xmin, ymin, xmax, ymax, columns, rows.
    native = (xmin, ymin, xmax, ymax, columns, rows) of a file: the window then
    follows its pixels, every k-th one if the DEM is finer than the output."""
    x0, y0, x1, y1 = box
    rx, ry = (x1 - x0) / out_w, (y1 - y0) / out_h
    if native is None or native[4] <= 0 or native[5] <= 0:
        x0, x1, y0, y1 = x0 - 4 * rx, x1 + 4 * rx, y0 - 4 * ry, y1 + 4 * ry
        return x0, y0, x1, y1, int(math.ceil((x1 - x0) / rx)), int(math.ceil((y1 - y0) / ry))
    nx0, ny0, nx1, ny1, nc, nr = native
    px, py = (nx1 - nx0) / nc, (ny1 - ny0) / nr
    k = max(1, int(min(rx / px, ry / py)))
    while (x1 - x0) / (px * k) * (y1 - y0) / (py * k) > limit:
        k += 1
    c0 = max(0, int(math.floor((x0 - nx0) / px)) - 3 * k)
    c1 = min(nc, int(math.ceil((x1 - nx0) / px)) + 3 * k)
    r0 = max(0, int(math.floor((ny1 - y1) / py)) - 3 * k)
    r1 = min(nr, int(math.ceil((ny1 - y0) / py)) + 3 * k)
    cols, rows = (c1 - c0) // k, (r1 - r0) // k
    if cols < 1 or rows < 1:
        return None
    c1, r1 = c0 + cols * k, r0 + rows * k
    return nx0 + c0 * px, ny1 - r1 * py, nx0 + c1 * px, ny1 - r0 * py, cols, rows


def cubic(arr, valid, gt, X, Y, nodata):
    """Cubic convolution (Catmull-Rom) at map coordinates, kept within the range
    of the cells used. Next to missing cells it falls back to bilinear."""
    out = bilinear(arr, valid, gt, X, Y, nodata)
    h, w = arr.shape
    if h < 4 or w < 4:
        return out
    c = (X - gt[0]) / gt[1] - 0.5
    r = (Y - gt[3]) / gt[5] - 0.5
    c0, r0 = np.floor(c).astype(np.int64), np.floor(r).astype(np.int64)
    m = (c0 >= 1) & (c0 < w - 2) & (r0 >= 1) & (r0 < h - 2)
    c0, r0, tc, tr = c0[m], r0[m], (c - np.floor(c))[m], (r - np.floor(r))[m]

    def weights(t):
        return (((-0.5 * t + 1.0) * t - 0.5) * t, (1.5 * t - 2.5) * t * t + 1.0,
                ((-1.5 * t + 2.0) * t + 0.5) * t, (0.5 * t - 0.5) * t * t)

    wc, wr = weights(tc), weights(tr)
    total = np.zeros(c0.shape)
    low, high = np.full(c0.shape, np.inf), np.full(c0.shape, -np.inf)
    good = np.ones(c0.shape, dtype=bool)
    for i in range(4):
        for j in range(4):
            v = arr[r0 + i - 1, c0 + j - 1]
            good &= valid[r0 + i - 1, c0 + j - 1]
            total += wr[i] * wc[j] * v
            np.minimum(low, v, out=low)
            np.maximum(high, v, out=high)
    out[m] = np.where(good, np.clip(total, low, high), out[m])
    return out
