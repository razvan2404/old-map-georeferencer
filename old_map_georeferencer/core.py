"""Core: projection fitting, similarity transform, GCP I/O, raster output."""

import math
import os

import numpy as np
from osgeo import gdal, osr
from qgis.core import (
    Qgis,
    QgsApplication,
    QgsCoordinateReferenceSystem,
    QgsCoordinateTransform,
    QgsPointXY,
    QgsProcessingException,
    QgsProject,
)

try:
    from pyproj import Transformer as _Transformer
except Exception:
    _Transformer = None


# --------------------------------------------------------------------------
# Projection families
#   uses: parameters written into the PROJ string
#   free: parameters solved from the GCPs (the rest are fixed or absorbed
#         by the similarity transform)
#   conic: changing lon_0 is a pure rotation -> solved from image orientation
# --------------------------------------------------------------------------
FAMILIES = {
    'Equidistant conic (eqdc)': dict(proj='eqdc', uses=['lat_0', 'lat_1', 'lat_2', 'lon_0'], free=['lat_1', 'lat_2'], conic=True),
    'Lambert conformal conic (lcc)': dict(proj='lcc', uses=['lat_0', 'lat_1', 'lat_2', 'lon_0'], free=['lat_1', 'lat_2'], conic=True),
    'Albers equal-area conic (aea)': dict(proj='aea', uses=['lat_0', 'lat_1', 'lat_2', 'lon_0'], free=['lat_1', 'lat_2'], conic=True),
    'Bonne (bonne)': dict(proj='bonne', uses=['lat_1', 'lon_0'], free=['lat_1', 'lon_0']),
    'Polyconic (poly)': dict(proj='poly', uses=['lat_0', 'lon_0'], free=['lon_0']),
    'Transverse Mercator (tmerc)': dict(proj='tmerc', uses=['lat_0', 'lon_0'], free=['lon_0']),
    'Cassini (cass)': dict(proj='cass', uses=['lat_0', 'lon_0'], free=['lon_0']),
    'Stereographic (stere)': dict(proj='stere', uses=['lat_0', 'lon_0'], free=['lat_0', 'lon_0']),
    'Lambert azimuthal equal-area (laea)': dict(proj='laea', uses=['lat_0', 'lon_0'], free=['lat_0', 'lon_0']),
    'Azimuthal equidistant (aeqd)': dict(proj='aeqd', uses=['lat_0', 'lon_0'], free=['lat_0', 'lon_0']),
    'Mercator (merc)': dict(proj='merc', uses=['lon_0'], free=[]),
    'Equirectangular (eqc)': dict(proj='eqc', uses=['lat_ts', 'lon_0'], free=['lat_ts']),
    'Sinusoidal (sinu)': dict(proj='sinu', uses=['lon_0'], free=['lon_0']),
    'Mollweide (moll)': dict(proj='moll', uses=['lon_0'], free=['lon_0']),
}
FAMILY_NAMES = list(FAMILIES)

ELLIPSOIDS = [
    ('Sphere (R = 6371 km)', '+R=6371000'),
    ('WGS84', '+ellps=WGS84'),
    ('Krassowsky 1940', '+ellps=krass'),
    ('Bessel 1841', '+ellps=bessel'),
    ('Clarke 1866', '+ellps=clrk66'),
    ('International 1924', '+ellps=intl'),
]

BAD = 1e12


# --------------------------------------------------------------------------
# Core math
# --------------------------------------------------------------------------
def projstr(spec, p, ellps, decimals=6):
    parts = ['+proj=' + spec['proj']]
    for k in spec['uses']:
        parts.append('+{}={}'.format(k, round(float(p[k]), decimals)))
    parts += [ellps, '+x_0=0', '+y_0=0', '+units=m', '+no_defs']
    return ' '.join(parts)


def project(proj, lon, lat):
    if _Transformer is not None:
        t = _Transformer.from_crs('EPSG:4326', proj + ' +type=crs', always_xy=True)
        x, y = t.transform(lon, lat)
        return np.asarray(x, float), np.asarray(y, float)
    crs = QgsCoordinateReferenceSystem.fromProj(proj)
    if not crs.isValid():
        raise ValueError('invalid CRS')
    ct = QgsCoordinateTransform(QgsCoordinateReferenceSystem('EPSG:4326'), crs,
                                QgsProject.instance().transformContext())
    xs, ys = [], []
    for a, b in zip(lon, lat):
        q = ct.transform(QgsPointXY(float(a), float(b)))
        xs.append(q.x())
        ys.append(q.y())
    return np.array(xs), np.array(ys)


def unproject(proj, x, y):
    """Projected -> lon/lat."""
    if _Transformer is not None:
        t = _Transformer.from_crs(proj + ' +type=crs', 'EPSG:4326', always_xy=True)
        lo, la = t.transform(x, y)
        return float(lo), float(la)
    crs = QgsCoordinateReferenceSystem.fromProj(proj)
    ct = QgsCoordinateTransform(crs, QgsCoordinateReferenceSystem('EPSG:4326'),
                                QgsProject.instance().transformContext())
    q = ct.transform(QgsPointXY(float(x), float(y)))
    return q.x(), q.y()


def helmert(col, row, X, Y):
    """Similarity transform pixel -> map (image rows point down).
    X = tx + A*col + B*row ; Y = ty + B*col - A*row"""
    n = len(col)
    M = np.zeros((2 * n, 4))
    rhs = np.empty(2 * n)
    M[0::2, 0], M[0::2, 1], M[0::2, 2], rhs[0::2] = col, row, 1.0, X
    M[1::2, 0], M[1::2, 1], M[1::2, 3], rhs[1::2] = -row, col, 1.0, Y
    sol = np.linalg.lstsq(M, rhs, rcond=None)[0]
    d = (rhs - M @ sol).reshape(n, 2)
    s = math.hypot(sol[0], sol[1])
    res = np.hypot(d[:, 0], d[:, 1]) / s if s > 0 else np.full(n, np.inf)
    return sol, res, float(np.sqrt(np.mean(res ** 2)))


def geotransform(sol):
    A, B, tx, ty = sol
    return (tx, A, B, ty, B, -A)


def nelder_mead(f, x0, steps, max_iter=400, xtol=1e-4, ftol=1e-7):
    n = len(x0)
    simplex = [np.array(x0, float)]
    for i in range(n):
        p = np.array(x0, float)
        p[i] += steps[i]
        simplex.append(p)
    vals = [f(p) for p in simplex]
    for _ in range(max_iter):
        order = np.argsort(vals)
        simplex = [simplex[i] for i in order]
        vals = [vals[i] for i in order]
        spread = max(np.max(np.abs(p - simplex[0])) for p in simplex[1:])
        if abs(vals[-1] - vals[0]) < ftol and spread < xtol:
            break
        c = np.mean(simplex[:-1], axis=0)
        xr = c + (c - simplex[-1])
        fr = f(xr)
        if fr < vals[0]:
            xe = c + 2.0 * (c - simplex[-1])
            fe = f(xe)
            simplex[-1], vals[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < vals[-2]:
            simplex[-1], vals[-1] = xr, fr
        else:
            xc = c + 0.5 * ((xr if fr < vals[-1] else simplex[-1]) - c)
            fc = f(xc)
            if fc < min(fr, vals[-1]):
                simplex[-1], vals[-1] = xc, fc
            else:
                b = simplex[0]
                simplex = [b] + [b + 0.5 * (p - b) for p in simplex[1:]]
                vals = [vals[0]] + [f(p) for p in simplex[1:]]
    i = int(np.argmin(vals))
    return simplex[i], vals[i]


def fit_family(name, lon, lat, col, row, ellps, upright=True):
    spec = FAMILIES[name]
    lat_min, lat_max = float(lat.min()), float(lat.max())
    r = lat_max - lat_min
    base = dict(lon_0=float(np.mean(lon)), lat_0=float(np.mean(lat)),
                lat_1=lat_min + r / 6.0, lat_2=lat_max - r / 6.0,
                lat_ts=float(np.mean(lat)))
    free = spec['free']

    def make(x):
        p = dict(base)
        p.update(zip(free, [float(v) for v in x]))
        return p

    def evaluate(p):
        for k, lim in (('lat_0', 90.0), ('lat_1', 89.5), ('lat_2', 89.5), ('lat_ts', 89.5)):
            if k in spec['uses'] and abs(p[k]) > lim:
                return None
        try:
            X, Y = project(projstr(spec, p, ellps), lon, lat)
        except Exception:
            return None
        if not (np.all(np.isfinite(X)) and np.all(np.isfinite(Y))):
            return None
        return helmert(col, row, X, Y)

    def objective(x):
        out = evaluate(make(x))
        return BAD if out is None else out[2]

    if free:
        x0 = [base[k] for k in free]
        steps = np.full(len(free), 3.0)
        x, _ = nelder_mead(objective, x0, steps)
        x, _ = nelder_mead(objective, x, steps * 0.2)
        p = make(x)
    else:
        p = dict(base)

    # Conics: lon_0 only rotates the graticule -> pick the one that keeps the image upright
    if spec.get('conic') and upright:
        def theta(lon0):
            out = evaluate(dict(p, lon_0=lon0))
            return None if out is None else math.atan2(out[0][1], out[0][0])
        la, ta = p['lon_0'], theta(p['lon_0'])
        lb, tb = la + 1.0, theta(la + 1.0)
        for _ in range(8):
            if ta is None or tb is None or abs(tb) < 1e-10 or tb == ta:
                break
            lc = lb - tb * (lb - la) / (tb - ta)
            la, ta, lb, tb = lb, tb, lc, theta(lc)
        if tb is not None:
            p['lon_0'] = ((lb + 180.0) % 360.0) - 180.0

    p['lon_0'] = ((p['lon_0'] + 180.0) % 360.0) - 180.0
    for k in p:
        p[k] = round(p[k], 4)
    out = evaluate(p)
    if out is None:
        raise ValueError('fit failed')
    sol, res, rms = out
    return dict(name=name, spec=spec, params=p, proj=projstr(spec, p, ellps, 4),
                sol=sol, res=res, rms=rms)


def read_points(path):
    """Read a QGIS Georeferencer .points file.
    Returns lon, lat, col, row, enabled (all points) and a note on the CRS."""
    crs_wkt, data = None, []
    with open(path, encoding='utf-8') as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s.startswith('#'):
                if s.upper().startswith('#CRS:'):
                    crs_wkt = s[5:].strip()
                continue
            if s.lower().startswith('mapx'):
                continue
            parts = s.split(',')
            if len(parts) < 4:
                continue
            mx, my, sx, sy = (float(v) for v in parts[:4])
            enabled = int(float(parts[4])) if len(parts) > 4 and parts[4].strip() else 1
            data.append((mx, my, sx, sy, enabled))
    if not data:
        raise QgsProcessingException('No GCPs found in ' + path)
    a = np.array(data, float)
    mx, my, col, sy, en = a[:, 0], a[:, 1], a[:, 2], a[:, 3], a[:, 4] > 0
    row = -sy if np.median(sy) <= 0 else sy  # QGIS stores -row for unreferenced scans
    note = 'GCP CRS: none in file, assuming EPSG:4326'
    if crs_wkt:
        crs = QgsCoordinateReferenceSystem.fromWkt(crs_wkt)
        if crs.isValid() and crs.authid() != 'EPSG:4326':
            ct = QgsCoordinateTransform(crs, QgsCoordinateReferenceSystem('EPSG:4326'),
                                        QgsProject.instance().transformContext())
            pts = [ct.transform(QgsPointXY(x, y)) for x, y in zip(mx, my)]
            mx = np.array([q.x() for q in pts])
            my = np.array([q.y() for q in pts])
            note = 'GCP CRS: {} -> converted to EPSG:4326'.format(crs.authid() or crs.description())
        else:
            note = 'GCP CRS: EPSG:4326'
    return mx, my, col, row, en, note


def write_points(path, gcps):
    """Write GCPs as a QGIS Georeferencer-compatible .points file (lon/lat)."""
    wkt = QgsCoordinateReferenceSystem('EPSG:4326').toWkt().replace('\n', ' ')
    lines = ['#CRS: ' + wkt, 'mapX,mapY,sourceX,sourceY,enable,dX,dY,residual']
    for g in gcps:
        lines.append('{},{},{},{},{},0,0,{}'.format(
            g['lon'], g['lat'], g['col'], -g['row'], 1 if g['enabled'] else 0,
            g['res'] if g.get('res') is not None else 0))
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')


def residuals(best, lon, lat, col, row):
    """Residual in pixels for any points (also disabled ones) under a fitted result."""
    X, Y = project(best['proj'], np.asarray(lon, float), np.asarray(lat, float))
    A, B, tx, ty = best['sol']
    Xp = tx + A * col + B * row
    Yp = ty + B * col - A * row
    return np.hypot(X - Xp, Y - Yp) / math.hypot(A, B)


def fit(names, lon, lat, col, row, ellps, upright=True, on_result=None, is_canceled=None):
    """Fit several families; returns results sorted by RMS (best first)."""
    results = []
    for nm in names:
        if is_canceled and is_canceled():
            break
        try:
            r = fit_family(nm, lon, lat, col, row, ellps, upright)
            results.append(r)
        except Exception as e:
            r = dict(name=nm, error=str(e))
        if on_result:
            on_result(r)
    results.sort(key=lambda r: r['rms'])
    return results


def find_blunder(best, lon, lat, col, row, ellps, upright=True):
    """If one point is far off the rest, refit without it and report where it
    actually sits (catches typos in lon/lat). Returns dict or None."""
    res = best['res']
    if len(res) < 6:
        return None
    i = int(np.argmax(res))
    if res[i] < max(5.0 * float(np.median(res)), 10.0):
        return None
    m = np.ones(len(res), bool)
    m[i] = False
    try:
        clean = fit_family(best['name'], lon[m], lat[m], col[m], row[m], ellps, upright)
    except Exception:
        return None
    if clean['rms'] > 0.5 * best['rms']:
        return None
    A, B, tx, ty = clean['sol']
    lo, la = unproject(clean['proj'], tx + A * col[i] + B * row[i], ty + B * col[i] - A * row[i])
    return dict(index=i, residual=float(res[i]), rms_before=best['rms'],
                rms_without=clean['rms'], lon=lo, lat=la)


def blunder_text(b, lon, lat, label):
    return ('Point {} looks wrong: entered {:.4g}, {:.4g} but it sits at {:.2f}, {:.2f} (lon, lat). '
            'Without it RMS {:.1f} -> {:.1f} px. Fix or untick it and fit again.').format(
        label, lon, lat, b['lon'], b['lat'], b['rms_before'], b['rms_without'])


def rotation_deg(best):
    return math.degrees(math.atan2(best['sol'][1], best['sol'][0]))


def proj_to_wkt(proj):
    srs = osr.SpatialReference()
    srs.ImportFromProj4(proj)
    return srs.ExportToWkt()


def layer_path(layer):
    return layer.source().split('|')[0]


def pixel_geotransform(path):
    """GDAL geotransform of a raster, or the pixel-space transform QGIS uses
    for rasters without georeferencing (x = col, y = -row). Returns (gt, georef)."""
    ds = gdal.Open(path)
    if ds is None:
        raise ValueError('Cannot open ' + path)
    try:
        gt = ds.GetGeoTransform(can_return_null=True)
    except TypeError:
        gt = ds.GetGeoTransform()
        if tuple(gt) == (0.0, 1.0, 0.0, 0.0, 0.0, 1.0):
            gt = None
    if gt is None:
        return (0.0, 1.0, 0.0, 0.0, 0.0, -1.0), False
    return tuple(gt), True


def apply_gt(gt, col, row):
    return gt[0] + col * gt[1] + row * gt[2], gt[3] + col * gt[4] + row * gt[5]


def invert_gt(gt, x, y):
    det = gt[1] * gt[5] - gt[2] * gt[4]
    dx, dy = x - gt[0], y - gt[3]
    return (gt[5] * dx - gt[2] * dy) / det, (-gt[4] * dx + gt[1] * dy) / det


def register_crs(proj, label):
    """Add (or update, by name) a user-defined CRS. Returns (crs, registered)."""
    crs = QgsCoordinateReferenceSystem.fromProj(proj)
    try:
        reg = QgsApplication.coordinateReferenceSystemRegistry()
    except AttributeError:
        return crs, False
    try:
        fmt = Qgis.CrsDefinitionFormat.Proj
    except AttributeError:
        fmt = None
    srsid = -1
    try:
        existing = [d for d in reg.userCrsList() if d.name == label]
        if existing:
            srsid = existing[0].id
            ok = reg.updateUserCrs(srsid, crs, label, fmt) if fmt is not None else reg.updateUserCrs(srsid, crs, label)
            if not ok:
                srsid = -1
        else:
            srsid = reg.addUserCrs(crs, label, fmt) if fmt is not None else reg.addUserCrs(crs, label)
    except Exception:
        srsid = -1
    if srsid and srsid > 0:
        return QgsCoordinateReferenceSystem('USER:{}'.format(srsid)), True
    return crs, False


def write_raster(src, dst, gt, wkt):
    if os.path.splitext(dst)[1].lower() == '.vrt':
        ds = gdal.Translate(dst, src, format='VRT')
    else:
        ds = gdal.Translate(dst, src, format='GTiff',
                            creationOptions=['COMPRESS=DEFLATE', 'TILED=YES', 'BIGTIFF=IF_SAFER'])
    ds = None
    ds = gdal.Open(dst, gdal.GA_Update)
    ds.SetGeoTransform(gt)
    ds.SetProjection(wkt)
    ds.FlushCache()
    ds = None


def write_world_file(src, gt):
    base, ext = os.path.splitext(src)
    wext = '.' + ext[1] + ext[-1] + 'w' if len(ext) >= 3 else '.wld'
    A, B, D, E = gt[1], gt[2], gt[4], gt[5]
    C = gt[0] + 0.5 * A + 0.5 * B
    F = gt[3] + 0.5 * D + 0.5 * E
    path = base + wext
    with open(path, 'w') as f:
        f.write('\n'.join('{:.10f}'.format(v) for v in (A, D, B, E, C, F)) + '\n')
    return path


