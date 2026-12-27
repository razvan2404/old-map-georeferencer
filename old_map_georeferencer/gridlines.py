"""Automatic detection of a regular kilometre grid on a scanned map sheet.

Own implementation of the approach described in:
  Rus, I., Balint, C., Craciunescu, V., Constantinescu, S., Ovejanu, I.,
  Bartos-Elekes, Zs. (2010). Automated georeference of the 1:20 000 Romanian maps
  under Lambert-Cholesky (1916-1959) projection system.
  Acta Geod. Geoph. Hung., 45(1), 105-111.
As in the article, grid lines are found with a linear (slant-stack, tau-p) Radon
transform restricted to the useful angles, and coordinates follow from the sheet
number. Differences: a comb of equally spaced lines is matched instead of single
peaks, and every intersection is then refined locally, so paper distortion is
measured instead of being averaged into straight lines.

Only numpy is needed. Pixel coordinates: 0,0 = top left corner of the top left pixel.
"""
import re

import numpy as np

# Values published at geo-spatial.org (Planurile Directoare de Tragere). The datum
# is not documented there. towgs84=0,0,0 only accounts for the different ellipsoid
# (about 350 m north-south); a remaining shift of tens of metres is expected.
LAMBERT_CHOLESKY = (
    '+proj=lcc +lat_1=45.04144889 +lat_0=45.04144889 +lon_0=24.31249722 '
    '+k_0=0.99844674 +x_0=500000 +y_0=504599.11 '
    '+a=6378249.2 +b=6356515 +towgs84=0,0,0 +units=m +no_defs')

SHEET_W, SHEET_H, STEP = 15000.0, 10000.0, 1000.0


class GridError(Exception):
    pass


# ---------------------------------------------------------------- sheet number
def sheet_origin(sheet):
    """South-west corner (E, N) in metres of a 1:20 000 sheet, e.g. '4667'."""
    s = re.sub(r'\D', '', str(sheet))
    if len(s) != 4:
        raise GridError('The sheet number must have 4 digits, e.g. 4667.')
    return int(s[:2]) * SHEET_W, int(s[2:]) * SHEET_H


def guess_sheet(name):
    """Sheet number from a file or layer name; '' when absent or ambiguous."""
    c = [a + b for a, b in re.findall(r'(?<!\d)(\d{2})[ _]?(\d{2})(?!\d)', name)]
    c = [x for x in c if 17 <= int(x[:2]) <= 60 and 34 <= int(x[2:]) <= 85]
    good = [x for x in c if not 1916 <= int(x) <= 1959] or c   # skip years
    return good[0] if len(set(good)) == 1 else ''


# --------------------------------------------------------------------- filters
def _shift_x(a, k):
    out = np.empty_like(a)
    if k > 0:
        out[:, k:] = a[:, :-k]
        out[:, :k] = a[:, :1]
    else:
        out[:, :k] = a[:, -k:]
        out[:, k:] = a[:, -1:]
    return out


def _ridge(a, d):
    """Thin dark vertical lines; wide dark areas give no response."""
    r = np.minimum(_shift_x(a, d), _shift_x(a, -d)) - a
    np.clip(r, 0, 60, out=r)
    return r


def _box(p, n):
    n = max(1, int(n)) | 1
    k = np.ones(n) / n
    q = np.pad(p, n // 2, mode='edge')
    return np.convolve(q, k, 'valid')


def _reduce(a, f):
    if f <= 1:
        return a
    h, w = a.shape[0] // f * f, a.shape[1] // f * f
    return a[:h, :w].reshape(h // f, f, w // f, f).mean(axis=(1, 3))


# --------------------------------------------------- partial Radon (slant stack)
def _strips(r, n):
    e = np.linspace(0, r.shape[0], n + 1).astype(int)
    p = np.array([r[a:b].mean(axis=0) for a, b in zip(e[:-1], e[1:])])
    return p, (e[:-1] + e[1:]) / 2.0


def _stack(p, yc, y0, m):
    """Mean of strip profiles along lines x = x0 + m * (y - y0)."""
    w = p.shape[1]
    x = np.arange(w)
    out = np.zeros(w)
    for q, y in zip(p, yc):
        out += np.interp(x + m * (y - y0), x, q, left=0, right=0)
    return out / len(p)


def _best_slope(p, yc, h, max_slope):
    y0 = h / 2.0
    bg = max(9, p.shape[1] // 60)

    def energy(m):
        s = _stack(p, yc, y0, m)
        return float(np.sum(np.clip(s - _box(s, bg), 0, None) ** 3))

    step = 1.0 / h                                   # half a pixel at the ends
    m = np.arange(-max_slope, max_slope + step, step)
    e = np.array([energy(v) for v in m])
    b = m[int(e.argmax())]
    f = np.linspace(b - step, b + step, 11)
    e = np.array([energy(v) for v in f])
    return float(f[int(e.argmax())])


def _profile(p, yc, h, m):
    s = _stack(p, yc, h / 2.0, m)
    s = s - _box(s, max(9, len(s) // 60))
    mad = np.median(np.abs(s - np.median(s))) * 1.4826 + 1e-9
    return np.clip(s / mad, 0, 12)


# ------------------------------------------------------------------ comb search
def _comb(z, n, s, pad, tol):
    """Best mean response of n+1 lines spaced s px. Returns score, offset, margin."""
    z = np.pad(z, pad)
    q = z.copy()
    for k in range(1, tol + 1):
        q[k:] = np.maximum(q[k:], z[:-k])
        q[:-k] = np.maximum(q[:-k], z[k:])
    last = len(q) - 1 - n * s
    if last < 0:
        return -1.0, 0.0, 0.0
    o = np.arange(0, int(last) + 1)
    tot = np.zeros(len(o))
    for k in range(n + 1):
        tot += q[np.minimum((o + k * s + 0.5).astype(int), len(q) - 1)]
    tot /= n + 1
    i = int(tot.argmax())
    far = np.abs(o - i) > 0.5 * s
    margin = tot[i] - (tot[far].max() if far.any() else 0.0)
    return float(tot[i]), float(o[i] - pad), float(margin)


def _find_combs(zx, zy, nx, ny, smin, smax):
    s = np.arange(smin, smax, 0.25)
    a = [_comb(zx, nx, v, max(2, int(0.015 * v)), 1) for v in s]
    b = [_comb(zy, ny, v, max(2, int(0.015 * v)), 1) for v in s]
    sa, sb = np.array([t[0] for t in a]), np.array([t[0] for t in b])
    best = (-1, 0, 0)
    for i, v in enumerate(s):                        # x and y may differ by 1.5 %
        j = np.nonzero(np.abs(s - v) <= 0.015 * v)[0]
        k = j[int(sb[j].argmax())]
        t = sa[i] * (nx + 1) + sb[k] * (ny + 1)
        if sa[i] > 0 and sb[k] > 0 and t > best[0]:
            best = (t, i, k)
    if best[0] <= 0:
        raise GridError('No regular grid found.')
    _, i, k = best
    return s[i], a[i], s[k], b[k]


# ----------------------------------------------------------- local refinement
def _measure(r, x, y, m, half_len, rad):
    """Offset of a near-vertical line at (x, y) from its predicted place."""
    h, w = r.shape
    y0, y1 = int(max(0, y - half_len)), int(min(h, y + half_len))
    if y1 - y0 < half_len * 0.4:
        return None
    n = 12
    e = np.linspace(y0, y1, n + 1).astype(int)
    t = np.arange(-rad - 6, rad + 7)
    prof, yc = [], []
    for a, b in zip(e[:-1], e[1:]):
        c = (a + b) / 2.0
        x0 = x + m * (c - y)
        i0 = int(np.floor(x0 + t[0] - 0.5))
        idx = np.arange(i0, i0 + len(t) + 1)
        ok = (idx >= 0) & (idx < w)
        v = np.zeros(len(idx))
        if ok.any():
            v[ok] = r[a:b, idx[ok]].mean(axis=0)
        prof.append(np.interp(x0 + t - 0.5, idx, v))
        yc.append(c)
    prof = np.minimum(np.array(prof), 30.0)          # one dark symbol cannot win
    yc = np.array(yc)
    best = None
    for dm in np.linspace(-0.012, 0.012, 13):
        s = np.zeros(len(t))
        for q, c in zip(prof, yc):
            s += np.interp(t + dm * (c - y), t, q)
        s = _box(s / n, 3)
        core = s[6:-6]
        i = int(core.argmax()) + 6
        if best is None or s[i] > best[0]:
            best = (s[i], i, s)
    v, i, s = best
    c = s[i - 1] - 2 * s[i] + s[i + 1]
    sub = 0.0 if c >= 0 else float(np.clip(0.5 * (s[i - 1] - s[i + 1]) / c, -0.5, 0.5))
    away = np.abs(np.arange(len(s)) - i) > 4
    noise = float(np.median(s[away])) + float(np.std(s[away])) + 1e-6
    return t[i] + sub, float(v) / noise


def _smooth_fit(i, j, v, tol):
    """Robust quadratic surface; returns values at all nodes and an inlier mask."""
    u, w = i / max(1.0, i.max()) * 2 - 1, j / max(1.0, j.max()) * 2 - 1
    A = np.column_stack([np.ones_like(u), u, w, u * w, u * u, w * w])
    ok = np.isfinite(v)
    for _ in range(12):
        if ok.sum() < 12:
            raise GridError('Too few grid intersections could be measured.')
        c = np.linalg.lstsq(A[ok], v[ok], rcond=None)[0]
        d = np.abs(v - A @ c)
        lim = max(tol, 3.5 * 1.4826 * float(np.median(d[ok])))
        lim = min(lim, 3 * tol)
        new = np.isfinite(v) & (np.nan_to_num(d, nan=1e9) <= lim)
        if (new == ok).all():
            break
        ok = new
    return A @ c, ok


def _along(v, tol):
    """Check offsets along each line (rows of v). A printed line is straight, but
    paper bends slowly, so each value must agree with its neighbours on the SAME
    line. Neighbouring lines may differ: folds and glued strips make steps."""
    pred, ok = np.full(v.shape, np.nan), np.zeros(v.shape, bool)
    pos = np.arange(v.shape[1], dtype=float)
    for r in range(v.shape[0]):
        x, fin = v[r], np.isfinite(v[r])
        if fin.sum() < 4:
            continue
        # robust start: the straight line through two nodes that most nodes support
        k, best = np.nonzero(fin)[0], None
        for a in range(len(k)):
            for b in range(a + 1, len(k)):
                g = x[k[a]] + (x[k[b]] - x[k[a]]) * (pos - pos[k[a]]) / (pos[k[b]] - pos[k[a]])
                e = np.abs(x - g)
                n = np.nansum(np.clip(1 - (e / (2 * tol)) ** 2, 0, None))
                if best is None or n > best[0]:
                    best = (n, g)
        good = fin & (np.nan_to_num(np.abs(x - best[1]), nan=1e9) < 2 * tol)
        if good.sum() < 4:
            continue
        for _ in range(8):
            q = np.empty(len(pos))
            for c in range(len(pos)):
                w = np.exp(-0.5 * ((pos - pos[c]) / 1.7) ** 2) * good
                w[c] = 0
                A = np.column_stack([np.ones(len(pos)), pos - pos[c]])
                M = (A * w[:, None]).T @ A + np.diag([1e-9, 0.15 * w.sum() + 1e-9])
                q[c] = np.linalg.solve(M, (A * w[:, None]).T @ np.where(good, x, 0))[0]
            new = fin & (np.nan_to_num(np.abs(x - q), nan=1e9) < tol)
            if (new == good).all() or new.sum() < 4:
                break
            good = new
        pred[r], ok[r] = q, good
    return pred, ok


# ------------------------------------------------------------------------ main
def detect(gray, nx=15, ny=10, max_angle=4.0, log=None, progress=None):
    """gray: 2-D array, 0 = black. Returns a dict with the (ny+1)*(nx+1) nodes.

    i counts lines from the west, j from the SOUTH edge of the sheet."""
    log = log or (lambda t: None)
    progress = progress or (lambda p: None)
    gray = np.asarray(gray, np.float32)
    H, W = gray.shape
    if min(H, W) < 600:
        raise GridError('The image is too small (at least about 1500 px wide is needed).')

    # 1. coarse: partial Radon on a reduced image
    f = max(1, int(round(W / 2600.0)))
    a = _reduce(gray, f)
    h, w = a.shape
    d = max(2, int(round(w / 16.0 * 0.018)))
    ms = np.tan(np.radians(max_angle))
    pv, yv = _strips(_ridge(a, d), 48)
    ph, yh = _strips(_ridge(a.T, d), 48)
    progress(10)
    mv = _best_slope(pv, yv, h, ms)
    progress(25)
    mh = _best_slope(ph, yh, w, ms)
    progress(40)
    log('Grid direction: vertical lines {:+.3f} deg, horizontal lines {:+.3f} deg'.format(
        -np.degrees(np.arctan(mv)), np.degrees(np.arctan(mh))))
    zx, zy = _profile(pv, yv, h, mv), _profile(ph, yh, w, mh)
    smax = min(w / float(nx), h / float(ny)) * 1.004
    sx, cx, sy, cy = _find_combs(zx, zy, nx, ny, 0.62 * smax, smax)
    progress(55)
    log('Grid step: {:.2f} x {:.2f} px'.format(sx * f, sy * f))
    log('Line strength {:.1f} / {:.1f}, lead over the next position {:.1f} / {:.1f}'.format(
        cx[0], cy[0], cx[2], cy[2]))
    warn = []
    if min(cx[0], cy[0]) < 3:
        warn.append('The grid is weak; check the points before using them.')
    if min(cx[2], cy[2]) < 0.25:
        warn.append('The grid might be shifted by one line; check the corner values.')

    # 2. predicted nodes, full resolution
    i, j = [v.ravel().astype(float) for v in np.meshgrid(np.arange(nx + 1), np.arange(ny + 1))]
    x0 = (cx[1] + 0.5 + i * sx) * f
    y0 = (cy[1] + 0.5 + (ny - j) * sy) * f
    X, Y = x0.copy(), y0.copy()
    for _ in range(4):
        X = x0 + mv * (Y - H / 2.0)
        Y = y0 + mh * (X - W / 2.0)

    # 3. refine every node on the lines that cross it
    s = (sx + sy) / 2.0 * f
    d = max(2, int(round(s * 0.018)))
    rv, rh = _ridge(gray, d), _ridge(gray.T, d)
    progress(65)
    tol = 0.01 * s                                   # 0.5 mm on a 1:20 000 sheet
    shape = (ny + 1, nx + 1)

    # scans trimmed at the neatline: the outer lines are cut, do not trust them
    edge = 0.04 * s
    cutx = (X < edge) | (X > W - edge)
    cuty = (Y < edge) | (Y > H - edge)
    # the same when the trimmed sheet sits slightly rotated on a black background
    q = max(3, int(edge))
    padded = np.pad(gray, q, constant_values=0)
    dark = np.zeros(len(i), bool)
    for k in np.nonzero((i == 0) | (i == nx) | (j == 0) | (j == ny))[0]:
        a, b = int(np.clip(X[k], 0, W - 1)), int(np.clip(Y[k], 0, H - 1))
        dark[k] = (padded[b:b + 2 * q + 1, a:a + 2 * q + 1] < 16).mean() > 0.12
    for v, end, cut in ((i, (0, nx), cutx), (j, (0, ny), cuty)):
        for n in end:
            line = v == n
            if (dark | cut)[line].mean() > 0.4:      # most of the line is cut: drop all of it
                cut |= line
    if cutx.any() or cuty.any():
        log('Sheet trimmed at the neatline: {} points on the image edge left out'.format(
            int((cutx | cuty).sum())))

    def measure(fx, fy, rad, qmin):
        PX, PY = X + fx, Y + fy
        dx, dy = np.full(len(i), np.nan), np.full(len(i), np.nan)
        for k in range(len(i)):
            g = _measure(rv, PX[k], PY[k], mv, 0.47 * s, rad)
            if g is not None and g[1] > qmin:
                dx[k] = PX[k] + g[0] - X[k]
            g = _measure(rh, PY[k], PX[k], mh, 0.47 * s, rad)
            if g is not None and g[1] > qmin:
                dy[k] = PY[k] + g[0] - Y[k]
        dx[cutx], dy[cuty] = np.nan, np.nan
        return dx, dy

    def check(dx, dy):
        px, ox = _along(dx.reshape(shape).T, tol)     # vertical lines
        py, oy = _along(dy.reshape(shape), tol)       # horizontal lines
        px, ox, py, oy = px.T.ravel(), ox.T.ravel(), py.ravel(), oy.ravel()
        for p, v, o in ((px, dx, ox), (py, dy, oy)):  # line not seen: use the whole sheet
            m = ~np.isfinite(p)
            if m.any():
                p[m] = _smooth_fit(i, j, np.where(o, v, np.nan), 2 * tol)[0][m]
        return px, ox, py, oy

    z = np.zeros(len(i))
    dx, dy = measure(z, z, int(0.12 * s), 2.0)
    fx, okx, fy, oky = check(dx, dy)
    progress(78)
    dx, dy = measure(fx, fy, max(3, int(0.02 * s)), 1.2)   # weak nodes, near the line
    fx, okx, fy, oky = check(dx, dy)
    good = okx & oky & ~cutx & ~cuty
    # last guard: nothing may stray more than 2.5 mm (1:20 000) from a smooth surface
    qx, _ = _smooth_fit(i, j, np.where(good, dx, np.nan), 0.03 * s)
    qy, _ = _smooth_fit(i, j, np.where(good, dy, np.nan), 0.03 * s)
    far = good & (np.hypot(np.nan_to_num(dx - qx), np.nan_to_num(dy - qy)) > 0.05 * s)
    good &= ~far
    usable = ~cutx & ~cuty
    if far.sum() > 3 or good.sum() < 0.8 * usable.sum():
        warn.append('Strong or irregular distortion: {} of {} usable points kept. '
                    'Check them on the map.'.format(int(good.sum()), int(usable.sum())))
    col = np.where(good, X + dx, X + fx)
    row = np.where(good, Y + dy, Y + fy)
    log('{} of {} intersections measured, {} rejected'.format(good.sum(), len(good), (~good).sum()))
    progress(90)
    return dict(i=i.astype(int), j=j.astype(int), col=col, row=row, good=good,
                step=s, warnings=warn)


def node_coords(res, sheet, step=STEP):
    e0, n0 = sheet_origin(sheet)
    return e0 + res['i'] * step, n0 + res['j'] * step


def similarity(col, row, X, Y):
    """X = tx + A col + B row, Y = ty + B col - A row (no shear, no resampling)."""
    n = len(col)
    o, z = np.ones(n), np.zeros(n)
    M = np.vstack([np.column_stack([col, row, o, z]), np.column_stack([-row, col, z, o])])
    A, B, tx, ty = np.linalg.lstsq(M, np.concatenate([X, Y]), rcond=None)[0]
    ex, ey = tx + A * col + B * row - X, ty + B * col - A * row - Y
    k = float(np.hypot(A, B))
    return tuple(float(v) for v in (tx, A, B, ty, B, -A)), np.hypot(ex, ey) / k, k
