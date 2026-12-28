"""Find where the map itself is on a scanned sheet.

Title, legend, margins and scan borders are left out. The result is a polygon
in scan pixels that follows the innermost frame line (neatline), including
paper distortion and, optionally, the parts drawn beyond the frame.

For each side of the sheet:
  1. straight dark lines are collected with a small slant stack;
  2. the neatline is the line with map content on its inner side and little
     content outside; grid lines have content on both sides, outer frame
     lines on neither;
  3. the line is followed along the sheet in short pieces.
A sheet cropped at the frame has no margin: there the scan edge is used, minus
the dark scanner border. No line at all: the limit of the content is used.
"""

import numpy as np

from .gridlines import _box, _ridge, _shift_x


class FrameError(Exception):
    pass


SIDES = ('top', 'right', 'bottom', 'left')


def _orient(a, side):
    """View with the wanted side as the left edge. Rows run along the side:
    left to right for top and bottom, top to bottom for left and right."""
    if side == 'left':
        return a
    if side == 'right':
        return a[:, ::-1]
    t = a.swapaxes(0, 1)
    return t if side == 'top' else t[:, ::-1]


def _back(side, depth, along, w, h):
    """Depth from the side + position along it -> (col, row)."""
    if side == 'left':
        return depth, along
    if side == 'right':
        return w - depth, along
    return (along, depth) if side == 'top' else (along, h - depth)


def _fit_line(x, y, tol, rounds=6):
    """Robust y = a + b x. Returns a, b and the points kept."""
    keep = np.ones(len(x), bool)
    a, b = float(np.median(y)), 0.0
    for k in range(rounds):
        if keep.sum() >= 2:
            b, a = np.polyfit(x[keep], y[keep], 1)
        new = np.abs(y - a - b * x) <= max(tol, tol * 2.0 ** (rounds - 2 - k))
        if new.sum() < max(2, 0.3 * len(x)):
            break
        keep = new
    return a, b, keep


def _dark_border(g, limit=48):
    """Width of the dark scanner border along the left edge, per row."""
    n = max(8, int(g.shape[1] * 0.15))
    d = g[:, :n] < limit
    run = np.where(d.all(axis=1), n, np.argmin(d, axis=1))
    run[run >= n] = 0
    if np.mean(run > 0) < 0.25:
        return None
    return run


def _content(rgb):
    """0..1 amount of detail per pixel, from fine contrast in all channels."""
    s = rgb.sum(axis=2) / 3.0
    gx = np.abs(np.diff(s, axis=1, append=s[:, -1:]))
    gy = np.abs(np.diff(s, axis=0, append=s[-1:]))
    return np.clip(np.maximum(gx, gy) / 24.0, 0, 1)


def _lines(r, x0, x1, max_slope, thr):
    """Straight lines in ridge image r (rows along the side) between depths
    x0 and x1. Returns [(coverage, depth at mid row, slope)]."""
    h = r.shape[0]
    pad = int(np.ceil(max_slope * h / 2.0)) + 2
    hi = min(r.shape[1], x1 + pad)
    b = (r[:, :hi] > thr).astype(np.float32)
    b = np.maximum(b, np.maximum(_shift_x(b, 1), _shift_x(b, -1)))
    n = 48
    e = np.linspace(0, h, n + 1).astype(int)
    p = np.array([b[i:j].mean(axis=0) for i, j in zip(e[:-1], e[1:])])
    yc = (e[:-1] + e[1:]) / 2.0 - h / 2.0
    x = np.arange(x0, min(x1, hi))
    best = np.zeros(len(x))
    slope = np.zeros(len(x))
    rows = np.arange(n)[:, None]
    for m in np.arange(-max_slope, max_slope + 1e-9, 1.0 / h):
        pos = np.clip(np.rint(x[None, :] + m * yc[:, None]).astype(int), 0, hi - 1)
        c = p[rows, pos].mean(axis=0)
        up = c > best
        best[up], slope[up] = c[up], m
    out = []
    for i in np.argsort(-best):
        if best[i] < 0.5:
            break
        if all(abs(x[i] - o[1]) > 3 for o in out):
            out.append((float(best[i]), float(x[i]), float(slope[i])))
        if len(out) >= 40:
            break
    return out


def _band(c, depth, slope, a, b, lo, hi):
    """Mean of c between depth+a and depth+b along a sloping line."""
    h = c.shape[0]
    y = np.arange(int(lo * h), int(hi * h), 3)
    v = []
    for t in np.linspace(a, b, max(2, int(abs(b - a)) + 1)):
        x = np.rint(depth + slope * (y - h / 2.0) + t).astype(int)
        ok = (x >= 0) & (x < c.shape[1])
        if ok.sum() > 0.5 * len(y):
            v.append(c[y[ok], x[ok]].mean())
    return float(np.mean(v)) if v else None


def _side(g, content, colour, log, name):
    """One side of the reduced sheet. Returns kind, depth, slope."""
    h, w = g.shape
    run = _dark_border(g)
    y = np.arange(h) - h / 2.0
    start, sslope = 0.0, 0.0
    if run is not None:
        ok = run > 0
        a, b, _ = _fit_line(y[ok], run[ok].astype(float), 2.0)
        # the line must clear the border along almost all of its length
        start, sslope = a + max(0.0, float(np.percentile(run - a - b * y, 97))), b
    band = max(6, int(round(0.012 * w)))
    x0, x1 = int(start) + 2, int(0.34 * w)
    r = _ridge(g, 4)
    thr = max(8.0, 1.2 * float(np.percentile(r[:, x0:x1], 85)))
    c = 0.5 * content + 0.5 * colour
    inner = _band(c, 0.5 * w, 0.0, -0.12 * w, 0.12 * w, 0.2, 0.8)
    cand = []
    lines = _lines(r, x0, x1, 0.03, thr)
    for cov, x, m in lines:
        ins = _band(c, x, m, 4, 4 + 2 * band, 0.08, 0.92)
        out = _band(c, x, m, -4 - band, -4, 0.08, 0.92)
        far = _band(c, x, m, -(x - start) + 2, -4, 0.08, 0.92)
        if ins is None or out is None or far is None:
            continue
        if far > 0.6 * max(ins, 0.5 * inner):
            continue            # map content outside: a grid line, a road ...
        cand.append((cov * (ins - max(out, 0.8 * far)), x, m, cov, ins, out))
    cand.sort(reverse=True)
    if cand and cand[0][0] > max(0.02, 0.12 * inner):
        s, x, m, cov, ins, out = cand[0]
        # nested frame lines: go on to the innermost one, past the band with
        # the degree labels
        reach = x + 0.045 * w
        for cov2, x2, m2 in sorted(lines, key=lambda t: t[1]):
            if not x + 3 < x2 <= reach or cov2 < 0.6 or abs(m2 - m) > 0.004:
                continue
            gap = _band(c, x, m, 3, x2 - x - 3, 0.08, 0.92) if x2 - x > 8 else 0.0
            new = _band(c, x2, m2, 4, 4 + 2 * band, 0.08, 0.92)
            if new is not None and (gap is None or gap < 0.7 * new):
                x, m, cov = x2, m2, cov2
        # still bare paper on the inner side (degree labels, a faint scale
        # border): move to where the map colours or details start
        new = _band(c, reach, m, 4, 4 + 2 * band, 0.08, 0.92)
        prof = np.array([_band(c, x, m, k, k + 1, 0.08, 0.92) or 0.0 for k in range(3, int(reach - x) + 8)])
        if new is not None and len(prof) > 14 and prof[1:7].mean() < 0.45 * new:
            for k in range(1, len(prof) - 6):
                if prof[k:k + 6].min() > 0.6 * new:
                    x += k + 2
                    break
        log('  {}: frame line, {:.0f}% of the side visible'.format(name, 100 * cov))
        return 'line', x, m
    edge = _band(c, start, sslope, 3, 3 + 2 * band, 0.08, 0.92)
    if edge is not None and edge > 0.45 * inner:
        log('  {}: no margin, using the edge of the scan{}'.format(
            name, '' if run is None else ' without the dark border'))
        return 'edge', start, sslope
    prof = _box(c[int(0.1 * h):int(0.9 * h)].mean(axis=0), 5)
    over = np.nonzero(prof[x0:x1] > 0.5 * inner)[0]
    if len(over):
        log('  {}: no frame line found, using the limit of the content. CHECK IT'.format(name))
        return 'content', float(x0 + over[0]), 0.0
    log('  {}: nothing found, using the edge of the scan. CHECK IT'.format(name))
    return 'edge', start, sslope


def _follow(r, depth, slope, f, pieces=24):
    """Trace a line of the reduced sheet on the finer ridge image r (f = finer
    pixels per reduced pixel). Returns positions along the side and depths."""
    h, w = r.shape
    e = np.linspace(0, h, pieces + 1).astype(int)
    rad = int(np.ceil(2.0 * f)) + 2
    ys, xs = [], []
    t = np.arange(-rad, rad + 1)
    for a, b in zip(e[:-1], e[1:]):
        yy = np.arange(a, b, max(1, (b - a) // 200))
        cx = (depth + 0.5) * f + slope * (yy - h / 2.0) - 0.5
        px = np.rint(cx[:, None] + t[None, :]).astype(int)
        v = np.minimum(r[yy[:, None], np.clip(px, 0, w - 1)], 40).mean(axis=0)
        k = int(np.argmax(v))
        if v[k] < 2.0 or v[k] < 1.6 * float(np.median(v)):
            continue
        lo, hi = max(0, k - 2), min(len(t), k + 3)
        q = v[lo:hi] - v[lo:hi].min()
        ys.append((a + b) / 2.0)
        xs.append((depth + 0.5) * f + slope * ((a + b) / 2.0 - h / 2.0)
                  + float((t[lo:hi] * q).sum() / max(q.sum(), 1e-9)))
    ys, xs = np.array(ys), np.array(xs)
    base = lambda y: (depth + 0.5) * f + slope * (y - h / 2.0)
    if len(ys) < 5:
        yy = np.array([0.0, float(h)])
        return yy, base(yy)
    a, b, keep = _fit_line(ys, xs, 1.2 * f)
    ys, xs = ys[keep], xs[keep]
    if len(xs) >= 5:            # one more pass against single bad pieces
        med = np.array([np.median(xs[max(0, i - 2):i + 3] - (a + b * ys[max(0, i - 2):i + 3]))
                        for i in range(len(xs))]) + a + b * ys
        xs = np.where(np.abs(xs - med) > 0.6 * f, med, xs)
    yy = np.concatenate([[0.0], ys, [float(h)]])
    return yy, np.concatenate([[a + b * 0 + (xs[0] - a - b * ys[0])], xs,
                               [a + b * h + (xs[-1] - a - b * ys[-1])]])


def _erode(m, n):
    for _ in range(n):
        p = np.pad(m, 1, mode='edge')
        m = p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    return m


def _dilate(m, n):
    return ~_erode(~m, n)


def _beyond(col, depth_at, max_depth):
    """Coloured map parts that continue outside the frame line, as an outward
    extent per row of the oriented view."""
    h, w = col.shape
    out = np.zeros(h)
    for y in range(h):
        x = int(round(depth_at[y]))
        if x < 6:
            continue
        s = col[y, :min(x + 3, w)][::-1]
        gap, last = 0, 0
        for k, v in enumerate(s):
            if v:
                last, gap = k, 0
            else:
                gap += 1
                if gap > 7:
                    break
        out[y] = max(0, last - 3) if last < x - 4 else 0
    out = np.array([np.median(out[max(0, i - 2):i + 3]) for i in range(h)])
    on = np.nonzero(out > 2)[0]         # bridge short breaks (a river, a label)
    for i, j in zip(on[:-1], on[1:]):
        if 1 < j - i <= 0.02 * h:
            out[i:j + 1] = np.interp(np.arange(i, j + 1), [i, j], [out[i], out[j]])
    keep = np.zeros(h, bool)
    i = 0
    while i < h:
        if out[i] <= 2:
            i += 1
            continue
        j = i
        while j < h and out[j] > 2:
            j += 1
        if j - i >= 0.012 * h and out[i:j].max() >= 0.006 * w:
            keep[i:j] = True
        i = j
    return np.where(keep, np.minimum(out, max_depth), 0)


def _meet(p, q):
    """Crossing of two polylines, or of their end segments extended."""
    best = None
    for i in range(len(p) - 1):
        for j in range(len(q) - 1):
            a, b, c, d = p[i], p[i + 1], q[j], q[j + 1]
            u, v = b - a, d - c
            det = u[0] * v[1] - u[1] * v[0]
            if abs(det) < 1e-9:
                continue
            s = ((c[0] - a[0]) * v[1] - (c[1] - a[1]) * v[0]) / det
            t = ((c[0] - a[0]) * u[1] - (c[1] - a[1]) * u[0]) / det
            miss = max(0, -s, s - 1) * np.hypot(*u) + max(0, -t, t - 1) * np.hypot(*v)
            if best is None or miss < best[0]:
                best = (miss, i, j, a + s * u)
    if best is None:
        raise FrameError('The sides of the frame do not cross.')
    return best[3]


def _simplify(p, tol):
    """Douglas-Peucker on an open polyline."""
    keep = np.zeros(len(p), bool)
    keep[[0, -1]] = True
    todo = [(0, len(p) - 1)]
    while todo:
        a, b = todo.pop()
        if b - a < 2:
            continue
        u = p[b] - p[a]
        n = np.hypot(*u)
        q = p[a + 1:b] - p[a]
        d = np.abs(u[0] * q[:, 1] - u[1] * q[:, 0]) / n if n > 0 else np.hypot(q[:, 0], q[:, 1])
        k = int(np.argmax(d))
        if d[k] > tol:
            keep[a + 1 + k] = True
            todo += [(a, a + 1 + k), (a + 1 + k, b)]
    return p[keep]


def detect(rgb, beyond=True, log=None, work=1400):
    """rgb: h x w x 3 array, 0..255. Returns dict(polygon, kinds, warnings);
    the polygon is an n x 2 array of (col, row) in pixels of rgb."""
    log = log or (lambda s: None)
    h, w = rgb.shape[:2]
    f = max(1, int(round(max(h, w) / float(work))))
    hh, ww = h // f * f, w // f * f
    small = rgb[:hh, :ww].reshape(hh // f, f, ww // f, f, 3).astype(np.float32).mean(axis=(1, 3))
    if min(small.shape[:2]) < 200:
        raise FrameError('The image is too small.')
    g = small @ np.array([0.299, 0.587, 0.114], np.float32)
    content = _content(small)

    # colour of the bare paper: the most common colour near the scan edges
    n = max(4, int(0.03 * min(g.shape)))
    ring = np.ones(g.shape, bool)
    ring[n:-n, n:-n] = False
    ring &= g > 60
    px = small[ring] if ring.sum() > 500 else small.reshape(-1, 3)
    q = (px // 12).astype(int)
    key = q[:, 0] * 1000000 + q[:, 1] * 1000 + q[:, 2]
    vals, cnt = np.unique(key, return_counts=True)
    paper = np.median(px[key == vals[np.argmax(cnt)]], axis=0)
    diff = small - paper
    chroma = np.hypot(diff[..., 0] - diff[..., 1], diff[..., 1] - diff[..., 2])
    colour = np.clip(np.abs(diff).max(axis=2) / 40.0, 0, 1)

    full = rgb[:hh, :ww].astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    sides, kinds, tint = {}, {}, None
    for s in SIDES:
        kind, depth, slope = _side(_orient(g, s), _orient(content, s), _orient(colour, s), log, s)
        kinds[s] = kind
        big = _orient(full, s)
        if kind == 'line':
            a, d = _follow(_ridge(big, max(3, int(1.5 * f) + 2)), depth, slope, f)
        else:
            a = np.array([0.0, float(big.shape[0])])
            d = np.maximum((depth + (0.5 if depth else 0)) * f + slope * (a - big.shape[0] / 2.0), 0)
        sides[s] = (a, d)
    del full

    lines = {}
    for s in SIDES:
        a, d = sides[s]
        c, r = _back(s, d, a, ww, hh)
        lines[s] = np.column_stack([c, r]).astype(float)
    corner = {('left', 'top'): None, ('top', 'right'): None, ('right', 'bottom'): None, ('bottom', 'left'): None}
    for k in corner:
        corner[k] = _meet(lines[k[0]], lines[k[1]])
    area_ok = np.hypot(*(corner[('left', 'top')] - corner[('right', 'bottom')])) > 0.4 * np.hypot(w, h)
    warnings = [] if area_ok else ['The frame found is small. Check it.']
    warnings += ['{} side: no frame line, check it.'.format(s) for s in SIDES if kinds[s] == 'content']

    if beyond:
        tint = _erode((chroma > 20) & (g > 60), 2)
        tint = _dilate(tint, 3)

    ends = {'top': (('left', 'top'), ('top', 'right')), 'bottom': (('bottom', 'left'), ('right', 'bottom')),
            'left': (('left', 'top'), ('bottom', 'left')), 'right': (('top', 'right'), ('right', 'bottom'))}
    parts = {}
    for s in SIDES:
        a, d = sides[s]
        k = 0 if s in ('top', 'bottom') else 1
        c0, c1 = corner[ends[s][0]], corner[ends[s][1]]
        lo, hi = c0[k], c1[k]
        m = (a > lo + f) & (a < hi - f)
        dep = lambda p: {'left': p[0], 'right': ww - p[0], 'top': p[1], 'bottom': hh - p[1]}[s]
        aa = np.concatenate([[lo], a[m], [hi]])
        dd = np.concatenate([[dep(c0)], d[m], [dep(c1)]])
        if beyond and kinds[s] == 'line':
            t = _orient(tint, s)
            y = (np.arange(t.shape[0]) + 0.5) * f
            ext = _beyond(t, np.interp(y, aa, dd) / f, 0.2 * t.shape[1])
            ext[(y < lo) | (y > hi)] = 0
            if ext.any():
                log('  {}: map continues beyond the frame (up to {:.0f} px)'.format(s, ext.max() * f))
                on = ext > 0
                near = on | np.roll(on, 1) | np.roll(on, -1)
                near &= (y > lo) & (y < hi)
                yy = np.concatenate([aa, y[near]])
                dd = np.concatenate([dd, np.interp(y[near], aa, dd) - ext[near] * f])
                o = np.argsort(yy, kind='stable')
                drop = np.interp(yy[o], y, on.astype(float)) > 0.99
                orig = o < len(aa)
                sel = ~(orig & drop)
                sel[[0, -1]] = True
                aa, dd = yy[o][sel], dd[o][sel]
        c, r = _back(s, np.maximum(dd, 0), aa, ww, hh)
        parts[s] = _simplify(np.column_stack([c, r]).astype(float), 0.25 * f)
    poly = np.vstack([parts['top'][:-1], parts['right'][:-1], parts['bottom'][::-1][:-1], parts['left'][::-1][:-1]])
    poly[:, 0] = np.clip(poly[:, 0], 0, w)
    poly[:, 1] = np.clip(poly[:, 1], 0, h)
    return dict(polygon=poly, kinds=kinds, warnings=warnings, step=f)


def inside_rows(rings, i0, i1, width):
    """Even-odd fill of polygon rings (col, row) for pixel rows i0..i1-1 of a
    raster of the given width. True where the pixel centre is inside."""
    out = np.zeros((i1 - i0, width), bool)
    segs = []
    for p in rings:
        p = np.asarray(p, float)
        if len(p) < 3:
            continue
        q = np.roll(p, -1, axis=0)
        segs.append(np.hstack([p, q]))
    if not segs:
        return out
    s = np.vstack(segs)
    for i in range(i0, i1):
        y = i + 0.5
        m = (s[:, 1] <= y) != (s[:, 3] <= y)
        if not m.any():
            continue
        t = s[m]
        x = np.sort(t[:, 0] + (y - t[:, 1]) * (t[:, 2] - t[:, 0]) / (t[:, 3] - t[:, 1]))
        for a, b in zip(x[::2], x[1::2]):
            j0 = min(width, max(0, int(np.ceil(a - 0.5))))
            j1 = min(width, max(0, int(np.ceil(b - 0.5))))
            out[i - i0, j0:j1] = True
    return out
