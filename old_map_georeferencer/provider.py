import math
import os

import numpy as np
from osgeo import gdal

from qgis.PyQt.QtCore import QCoreApplication, QVariant
from qgis.PyQt.QtGui import QIcon
from qgis.core import (
    Qgis,
    QgsCoordinateReferenceSystem,
    QgsFeature,
    QgsField,
    QgsFields,
    QgsGeometry,
    QgsProcessing,
    QgsProcessingAlgorithm,
    QgsProcessingException,
    QgsProcessingOutputNumber,
    QgsProcessingOutputString,
    QgsCoordinateTransform,
    QgsPointXY,
    QgsProcessingParameterBoolean,
    QgsProcessingParameterFeatureSink,
    QgsProcessingParameterFeatureSource,
    QgsProcessingParameterFileDestination,
    QgsProcessingParameterNumber,
    QgsProcessingUtils,
    QgsRasterFileWriter,
    QgsRasterPipe,
    QgsRectangle,
    QgsProcessingParameterEnum,
    QgsProcessingParameterFile,
    QgsProcessingParameterString,
    QgsProcessingParameterRasterDestination,
    QgsProcessingParameterRasterLayer,
    QgsProcessingProvider,
    QgsProject,
    QgsWkbTypes,
)

from . import core, frame, gridlines, warp

ICON = os.path.join(os.path.dirname(__file__), 'icon.svg')
try:
    POLYGONS = Qgis.ProcessingSourceType.VectorPolygon
except AttributeError:
    POLYGONS = QgsProcessing.TypeVectorPolygon
OUTSIDE = ['0 m (sea level)',
           '0 m, with the relief lowered so that its lowest point is 0 (no pedestal)',
           'NoData']


class OldMapProvider(QgsProcessingProvider):
    def loadAlgorithms(self):
        self.addAlgorithm(FitProjectionGeoreference())
        self.addAlgorithm(WarpDemToMap())
        self.addAlgorithm(AutoGridGeoreference())
        self.addAlgorithm(DetectMapFrame())

    def id(self):
        return 'oldmapgeoref'

    def name(self):
        return 'Old Map Georeferencer'

    def icon(self):
        return QIcon(ICON)


class FitProjectionGeoreference(QgsProcessingAlgorithm):
    INPUT = 'INPUT'
    GCPS = 'GCPS'
    FAMILY = 'FAMILY'
    ELLPS = 'ELLPS'
    UPRIGHT = 'UPRIGHT'
    WORLDFILE = 'WORLDFILE'
    REGISTER = 'REGISTER'
    SETPROJECT = 'SETPROJECT'
    OUTPUT = 'OUTPUT'

    def tr(self, s):
        return QCoreApplication.translate('FitProjectionGeoreference', s)

    def createInstance(self):
        return FitProjectionGeoreference()

    def name(self):
        return 'fitprojectiongeoreference'

    def displayName(self):
        return self.tr('Georeference old map in its own projection')

    def icon(self):
        return QIcon(ICON)

    def shortHelpString(self):
        return self.tr(
            'Fits the projection parameters to graticule GCPs (.points, lon/lat) and places '
            'the image with shift/scale/rotation only. No resampling.\n\n'
            '.vrt output keeps the original pixels; other extensions write a GeoTIFF copy.\n\n'
            'Auto tries every projection family; ranking is in the log.'
        )

    def flags(self):
        try:
            return super().flags() | Qgis.ProcessingAlgorithmFlag.NoThreading
        except AttributeError:
            return super().flags() | QgsProcessingAlgorithm.FlagNoThreading

    def initAlgorithm(self, config=None):
        self.addParameter(QgsProcessingParameterRasterLayer(self.INPUT, self.tr('Scanned map')))
        self.addParameter(QgsProcessingParameterFile(self.GCPS, self.tr('GCP file (.points)'),
                                                     extension='points'))
        self.addParameter(QgsProcessingParameterEnum(self.FAMILY, self.tr('Projection'),
                                                     options=['Auto (try all)'] + core.FAMILY_NAMES,
                                                     defaultValue=0))
        self.addParameter(QgsProcessingParameterEnum(self.ELLPS, self.tr('Ellipsoid'),
                                                     options=[e[0] for e in core.ELLIPSOIDS],
                                                     defaultValue=0))
        self.addParameter(QgsProcessingParameterBoolean(
            self.UPRIGHT, self.tr('Conic projections: keep image unrotated'), defaultValue=True))
        self.addParameter(QgsProcessingParameterBoolean(
            self.REGISTER, self.tr('Register fitted CRS under User Defined'), defaultValue=True))
        self.addParameter(QgsProcessingParameterBoolean(
            self.SETPROJECT, self.tr('Set project CRS to fitted CRS'), defaultValue=True))
        self.addParameter(QgsProcessingParameterBoolean(
            self.WORLDFILE, self.tr('Also write world file next to the scan'), defaultValue=False))
        self.addParameter(QgsProcessingParameterRasterDestination(
            self.OUTPUT, self.tr('Georeferenced map (.vrt = no pixel copy)')))
        self.addOutput(QgsProcessingOutputString('PROJ', self.tr('Fitted PROJ string')))
        self.addOutput(QgsProcessingOutputString('FAMILY_NAME', self.tr('Projection family')))
        self.addOutput(QgsProcessingOutputNumber('RMS_PX', self.tr('RMS residual (pixels)')))

    def processAlgorithm(self, parameters, context, feedback):
        layer = self.parameterAsRasterLayer(parameters, self.INPUT, context)
        if layer is None:
            raise QgsProcessingException('Invalid raster')
        src = core.layer_path(layer)
        fam_idx = self.parameterAsEnum(parameters, self.FAMILY, context)
        ellps = core.ELLIPSOIDS[self.parameterAsEnum(parameters, self.ELLPS, context)][1]
        upright = self.parameterAsBool(parameters, self.UPRIGHT, context)
        dst = self.parameterAsOutputLayer(parameters, self.OUTPUT, context)

        lon, lat, col, row, en, note = core.read_points(self.parameterAsFile(parameters, self.GCPS, context))
        lon, lat, col, row = lon[en], lat[en], col[en], row[en]
        feedback.pushInfo('{} enabled GCPs. {}'.format(len(lon), note))
        if len(lon) < 4:
            raise QgsProcessingException('Need at least 4 enabled GCPs (10+ recommended).')

        names = core.FAMILY_NAMES if fam_idx == 0 else [core.FAMILY_NAMES[fam_idx - 1]]
        done = [0]

        def on_result(r):
            done[0] += 1
            if 'error' in r:
                feedback.pushInfo('{:38s} failed ({})'.format(r['name'], r['error']))
            else:
                feedback.pushInfo('{:38s} RMS {:9.2f} px   {}'.format(r['name'], r['rms'], r['proj']))
            feedback.setProgress(100.0 * done[0] / len(names))

        results = core.fit(names, lon, lat, col, row, ellps, upright, on_result, feedback.isCanceled)
        if not results:
            raise QgsProcessingException('No projection could be fitted.')
        best = results[0]
        gt = core.geotransform(best['sol'])

        feedback.pushInfo('')
        feedback.pushInfo('BEST: ' + best['name'])
        feedback.pushInfo('PROJ: ' + best['proj'])
        feedback.pushInfo('RMS {:.2f} px | rotation {:.4f} deg'.format(best['rms'], core.rotation_deg(best)))
        for k, (a, b, e) in enumerate(zip(lon, lat, best['res'])):
            feedback.pushInfo('  {:3d}  lon {:9.4f}  lat {:8.4f}  {:8.2f} px'.format(k + 1, a, b, e))

        b = core.find_blunder(best, lon, lat, col, row, ellps, upright)
        if b is not None:
            feedback.reportError(core.blunder_text(b, lon[b['index']], lat[b['index']], b['index'] + 1))

        core.write_raster(src, dst, gt, core.proj_to_wkt(best['proj']))
        if self.parameterAsBool(parameters, self.WORLDFILE, context):
            feedback.pushInfo('World file: ' + core.write_world_file(src, gt))

        crs = None
        if self.parameterAsBool(parameters, self.REGISTER, context):
            label = '{} [{}]'.format(layer.name(), best['spec']['proj'])
            crs, ok = core.register_crs(best['proj'], label)
            feedback.pushInfo(('Registered user CRS: ' if ok else 'Could not register CRS: ') + label)
        if self.parameterAsBool(parameters, self.SETPROJECT, context):
            if crs is None:
                crs = QgsCoordinateReferenceSystem.fromProj(best['proj'])
            QgsProject.instance().setCrs(crs)

        return {self.OUTPUT: dst, 'PROJ': best['proj'],
                'FAMILY_NAME': best['name'], 'RMS_PX': best['rms']}


class WarpDemToMap(QgsProcessingAlgorithm):
    MAP = 'MAP'
    GCPS = 'GCPS'
    DEM = 'DEM'
    WIDTH = 'WIDTH'
    SMOOTH = 'SMOOTH'
    CLIP = 'CLIP'
    FRAME = 'FRAME'
    OUTSIDE = 'OUTSIDE'
    OUTPUT = 'OUTPUT'
    PNG = 'PNG'

    def tr(self, s):
        return QCoreApplication.translate('WarpDemToMap', s)

    def createInstance(self):
        return WarpDemToMap()

    def name(self):
        return 'warpdemtomap'

    def displayName(self):
        return self.tr('Warp DEM to old map')

    def icon(self):
        return QIcon(ICON)

    def shortHelpString(self):
        return self.tr(
            'Bends a DEM into the pixel grid of a georeferenced old map, using the GCP '
            'residuals (page fold, paper shrinkage, cartographic offsets). The scan stays '
            'untouched; the DEM follows it, so relief lines up with printed coastlines.\n\n'
            'Map: the output of Apply / the georeference algorithm.\n'
            'GCPs: same .points file, optionally with extra points on coastlines and islands.\n'
            'Width 0 = same size as the scan.\n'
            'Smoothing 0 = output passes exactly through every GCP; raise it (e.g. 0.001) '
            'if one point pulls the relief locally.\n\n'
            'Clip to the map frame: the relief is kept only inside the map itself; title, legend '
            'and margins stay flat. With no polygon layer the frame is detected automatically. '
            'To correct it, run "Detect map frame", edit the polygon and choose it here.\n\n'
            'Optional 16-bit PNG: heightmap for Blender, min..max stretched to 0..65535.'
        )

    def initAlgorithm(self, config=None):
        self.addParameter(QgsProcessingParameterRasterLayer(self.MAP, self.tr('Georeferenced map')))
        self.addParameter(QgsProcessingParameterFile(self.GCPS, self.tr('GCP file (.points)'),
                                                     extension='points'))
        self.addParameter(QgsProcessingParameterRasterLayer(self.DEM, self.tr('DEM (any CRS, also web terrain)')))
        self.addParameter(QgsProcessingParameterNumber(
            self.WIDTH, self.tr('Output width in pixels (0 = scan width)'),
            QgsProcessingParameterNumber.Integer if not hasattr(Qgis, 'ProcessingNumberParameterType')
            else Qgis.ProcessingNumberParameterType.Integer, defaultValue=0, minValue=0))
        self.addParameter(QgsProcessingParameterNumber(
            self.SMOOTH, self.tr('Smoothing'),
            QgsProcessingParameterNumber.Double if not hasattr(Qgis, 'ProcessingNumberParameterType')
            else Qgis.ProcessingNumberParameterType.Double, defaultValue=0.0, minValue=0.0))
        self.addParameter(QgsProcessingParameterBoolean(
            self.CLIP, self.tr('Clip to the map frame'), defaultValue=True))
        self.addParameter(QgsProcessingParameterFeatureSource(
            self.FRAME, self.tr('Map frame polygon (empty = detect automatically)'), [POLYGONS], optional=True))
        self.addParameter(QgsProcessingParameterEnum(
            self.OUTSIDE, self.tr('Outside the frame'), options=OUTSIDE, defaultValue=0))
        self.addParameter(QgsProcessingParameterRasterDestination(self.OUTPUT, self.tr('Warped DEM (GeoTIFF)')))
        self.addParameter(QgsProcessingParameterFileDestination(
            self.PNG, self.tr('16-bit PNG heightmap'), fileFilter='PNG (*.png)', optional=True,
            createByDefault=False))
        self.addOutput(QgsProcessingOutputNumber('MIN', self.tr('Minimum elevation')))
        self.addOutput(QgsProcessingOutputNumber('MAX', self.tr('Maximum elevation')))

    def prepareAlgorithm(self, parameters, context, feedback):
        m = self.parameterAsRasterLayer(parameters, self.MAP, context)
        d = self.parameterAsRasterLayer(parameters, self.DEM, context)
        if m is None or d is None:
            raise QgsProcessingException('Invalid map or DEM layer')
        self.map_path = core.layer_path(m)
        self.map_crs = m.crs()
        self.map_name = m.name()
        self.dem_provider = d.dataProvider().clone()
        self.dem_crs = d.crs()
        self.ctx = context.transformContext()
        return True

    def processAlgorithm(self, parameters, context, feedback):
        gt, georef = core.pixel_geotransform(self.map_path)
        if not georef:
            raise QgsProcessingException('The map is not georeferenced. Use the output of Apply.')
        ds = gdal.Open(self.map_path)
        map_w, map_h, map_wkt = ds.RasterXSize, ds.RasterYSize, ds.GetProjection()
        ds = None

        out_w = self.parameterAsInt(parameters, self.WIDTH, context) or map_w
        out_h = int(round(map_h * out_w / float(map_w)))
        f = map_w / float(out_w)
        smooth = self.parameterAsDouble(parameters, self.SMOOTH, context)

        rings = None
        if self.parameterAsBool(parameters, self.CLIP, context):
            rings = self.frame_rings(parameters, context, feedback, gt)
            rings = [q / f for q in rings]
        outside = self.parameterAsEnum(parameters, self.OUTSIDE, context)

        # GCPs -> true map coordinates
        lon, lat, col, row, en, note = core.read_points(self.parameterAsFile(parameters, self.GCPS, context))
        lon, lat, col, row = lon[en], lat[en], col[en], row[en]
        ct = QgsCoordinateTransform(QgsCoordinateReferenceSystem('EPSG:4326'), self.map_crs, self.ctx)
        pts = [ct.transform(QgsPointXY(float(a), float(b))) for a, b in zip(lon, lat)]
        X = np.array([q.x() for q in pts])
        Y = np.array([q.y() for q in pts])
        tps, d = warp.displacement_field(gt, col, row, X, Y, smooth)
        r = np.hypot(d[:, 0], d[:, 1])
        feedback.pushInfo('{} GCPs, residual of the georeferenced map: RMS {:.1f} px, max {:.1f} px'.format(
            len(r), float(np.sqrt(np.mean(r ** 2))), float(r.max())))
        feedback.pushInfo('Output {} x {} px ({:.3f} scan px per output px)'.format(out_w, out_h, f))

        # true coordinates of output pixels (coarse grid)
        GX, GY, step = warp.coarse_grid(gt, tps, map_w, map_h, out_w, out_h)
        feedback.setProgress(5)

        # The same points in the DEM's own CRS. The DEM is read in its own pixels and
        # interpolated once, so its cells do not turn into steps.
        to_dem = QgsCoordinateTransform(self.map_crs, self.dem_crs, self.ctx)
        shape = GX.shape
        pts = [to_dem.transform(QgsPointXY(float(a), float(b))) for a, b in zip(GX.ravel(), GY.ravel())]
        GX = np.array([q.x() for q in pts]).reshape(shape)
        GY = np.array([q.y() for q in pts]).reshape(shape)
        box = (float(GX.min()), float(GY.min()), float(GX.max()), float(GY.max()))
        native = None
        if self.dem_provider.name() == 'gdal':
            e = self.dem_provider.extent()
            native = (e.xMinimum(), e.yMinimum(), e.xMaximum(), e.yMaximum(),
                      self.dem_provider.xSize(), self.dem_provider.ySize())
        window = warp.dem_window(box, out_w, out_h, native)
        if window is None:
            raise QgsProcessingException('The DEM does not cover the map.')
        xmin, ymin, xmax, ymax, ncols, nrows = window
        feedback.pushInfo('Reading DEM: {} x {} px in its own CRS ...'.format(ncols, nrows))
        tmp = QgsProcessingUtils.generateTempFilename('dem_window.tif')
        pipe = QgsRasterPipe()
        pipe.set(self.dem_provider)
        writer = QgsRasterFileWriter(tmp)
        writer.setOutputFormat('GTiff')
        extent = QgsRectangle(xmin, ymin, xmax, ymax)
        try:
            err = writer.writeRaster(pipe, ncols, nrows, extent, self.dem_crs, self.ctx)
        except TypeError:
            err = writer.writeRaster(pipe, ncols, nrows, extent, self.dem_crs)
        if not (err == 0 or str(err).endswith(('NoError', 'Success'))):
            raise QgsProcessingException('Could not read the DEM ({})'.format(err))
        if feedback.isCanceled():
            return {}
        feedback.setProgress(40)

        src = gdal.Open(tmp)
        band = src.GetRasterBand(1)
        dem = band.ReadAsArray().astype(np.float64)
        dem_gt = src.GetGeoTransform()
        dem_nd = band.GetNoDataValue()
        src = None
        valid = np.isfinite(dem)
        if dem_nd is not None:
            valid &= dem != dem_nd
        nodata = -32768.0

        # write warped DEM
        dst = self.parameterAsOutputLayer(parameters, self.OUTPUT, context)
        drv = gdal.GetDriverByName('GTiff')
        out = drv.Create(dst, out_w, out_h, 1, gdal.GDT_Float32,
                         ['TILED=YES', 'COMPRESS=DEFLATE', 'PREDICTOR=3', 'BIGTIFF=IF_SAFER'])
        out.SetGeoTransform((gt[0], gt[1] * f, gt[2] * f, gt[3], gt[4] * f, gt[5] * f))
        out.SetProjection(map_wkt)
        ob = out.GetRasterBand(1)
        ob.SetNoDataValue(nodata)
        vmin, vmax = np.inf, -np.inf
        missing = 0
        block = 256
        for i0 in range(0, out_h, block):
            if feedback.isCanceled():
                break
            i1 = min(out_h, i0 + block)
            Xb = warp.interp_rows(GX, step, i0, i1, out_w)
            Yb = warp.interp_rows(GY, step, i0, i1, out_w)
            vals = warp.cubic(dem, valid, dem_gt, Xb, Yb, nodata)
            if rings is not None:
                ins = frame.inside_rows(rings, i0, i1, out_w)
                missing += int((ins & (vals == nodata)).sum())
                vals[~ins] = nodata
            ok = vals != nodata
            if ok.any():
                vmin = min(vmin, float(vals[ok].min()))
                vmax = max(vmax, float(vals[ok].max()))
            ob.WriteArray(vals.astype(np.float32), 0, i0)
            feedback.setProgress(40 + 50.0 * i1 / out_h)
        feedback.pushInfo('Elevation range: {:.1f} .. {:.1f}'.format(vmin, vmax))
        if missing:
            feedback.reportError('WARNING: {} pixels inside the frame have no elevation. '
                                 'The DEM does not cover the whole map.'.format(missing))
        if rings is not None and outside != 2 and np.isfinite(vmin) and not feedback.isCanceled():
            base = vmin if outside == 1 else 0.0
            for i0 in range(0, out_h, block):
                i1 = min(out_h, i0 + block)
                a = ob.ReadAsArray(0, i0, out_w, i1 - i0).astype(np.float64)
                ins = frame.inside_rows(rings, i0, i1, out_w)
                a = np.where(a == nodata, np.where(ins, nodata, 0.0), a - base)
                ob.WriteArray(a.astype(np.float32), 0, i0)
            vmin, vmax = min(vmin - base, 0.0), max(vmax - base, 0.0)
            feedback.pushInfo('Outside the frame: 0 m.' + (
                ' Relief lowered by {:.1f} m.'.format(base) if base else ''))
            feedback.pushInfo('Range in the file: {:.1f} .. {:.1f}'.format(vmin, vmax))
        ob.FlushCache()
        out = None

        png = self.parameterAsFileOutput(parameters, self.PNG, context)
        if png and np.isfinite(vmin) and vmax > vmin:
            src = gdal.Open(dst)
            a = src.GetRasterBand(1).ReadAsArray().astype(np.float64)
            src = None
            a = np.where(a == nodata, vmin, a)      # NoData = lowest value
            a = np.clip((a - vmin) / (vmax - vmin) * 65535.0, 0, 65535).astype(np.uint16)
            mem = gdal.GetDriverByName('MEM').Create('', out_w, out_h, 1, gdal.GDT_UInt16)
            mem.GetRasterBand(1).WriteArray(a)
            gdal.GetDriverByName('PNG').CreateCopy(
                png, mem, 0, ['DESCRIPTION=elevation {:.3f} {:.3f}'.format(vmin, vmax)])
            mem = None
            feedback.pushInfo('PNG: 0 = {:.1f}, 65535 = {:.1f}'.format(vmin, vmax))
        feedback.setProgress(100)
        return {self.OUTPUT: dst, self.PNG: png, 'MIN': vmin, 'MAX': vmax}

    def frame_rings(self, parameters, context, feedback, gt):
        """Rings of the clip polygon in scan pixels."""
        source = self.parameterAsSource(parameters, self.FRAME, context)
        if source is None:
            feedback.pushInfo('Map frame: detecting ...')
            return [find_frame(self.map_path, True, feedback)]
        ct = QgsCoordinateTransform(source.sourceCrs(), self.map_crs, self.ctx)
        rings = []
        for ft in source.getFeatures():
            g = QgsGeometry(ft.geometry())
            if g.isEmpty():
                continue
            g.transform(ct)
            for part in (g.asMultiPolygon() if g.isMultipart() else [g.asPolygon()]):
                for ring in part:
                    x = np.array([q.x() for q in ring])
                    y = np.array([q.y() for q in ring])
                    rings.append(np.column_stack(core.invert_gt(gt, x, y)))
        if not rings:
            raise QgsProcessingException('The map frame layer has no polygon.')
        feedback.pushInfo('Map frame: {} ring(s) from "{}"'.format(len(rings), source.sourceName()))
        return rings


def read_rgb(path, max_size=6000):
    """Raster as h x w x 3 bytes, reduced. Returns the array and its scale."""
    ds = gdal.Open(path)
    if ds is None:
        raise QgsProcessingException('Cannot open ' + path)
    W, H = ds.RasterXSize, ds.RasterYSize
    k = min(1.0, max_size / float(max(W, H)))
    w, h = max(1, int(round(W * k))), max(1, int(round(H * k)))
    table = ds.GetRasterBand(1).GetColorTable()

    def band(n, alg):
        return ds.GetRasterBand(n).ReadAsArray(0, 0, W, H, buf_xsize=w, buf_ysize=h, resample_alg=alg)

    if ds.RasterCount >= 3:
        a = [band(n, gdal.GRIORA_Average).astype(np.float32) for n in (1, 2, 3)]
    elif table is not None:
        lut = np.zeros((65536, 3), np.float32)
        for n in range(table.GetCount()):
            lut[n] = table.GetColorEntry(n)[:3]
        c = lut[band(1, gdal.GRIORA_NearestNeighbour).astype(int)]
        a = [c[..., 0], c[..., 1], c[..., 2]]
    else:
        a = [band(1, gdal.GRIORA_Average).astype(np.float32)] * 3
    ds = None
    top = max(float(v.max()) for v in a)
    s = 255.0 if top <= 1.0 else (255.0 / top if top > 255.0 else 1.0)
    rgb = np.stack([np.clip(v * s, 0, 255).astype(np.uint8) for v in a], axis=2)
    return rgb, W / float(w), H / float(h)


def find_frame(path, beyond, feedback):
    """Detected map frame as (col, row) in pixels of the raster."""
    rgb, fx, fy = read_rgb(path)
    try:
        res = frame.detect(rgb, beyond, feedback.pushInfo)
    except frame.FrameError as e:
        raise QgsProcessingException('Map frame: {} Draw the polygon by hand.'.format(e))
    for t in res['warnings']:
        feedback.reportError('WARNING: ' + t)
    return res['polygon'] * np.array([fx, fy])


class DetectMapFrame(QgsProcessingAlgorithm):
    INPUT = 'INPUT'
    BEYOND = 'BEYOND'
    OUTPUT = 'OUTPUT'

    def tr(self, s):
        return QCoreApplication.translate('DetectMapFrame', s)

    def createInstance(self):
        return DetectMapFrame()

    def name(self):
        return 'detectmapframe'

    def displayName(self):
        return self.tr('Detect map frame')

    def icon(self):
        return QIcon(ICON)

    def shortHelpString(self):
        return self.tr(
            'Finds the map itself on a scanned sheet, without title, legend, margins and dark '
            'scan borders, and writes it as a polygon. The polygon follows the innermost frame '
            'line, paper distortion included.\n\n'
            'Parts beyond the frame: coloured map parts drawn over the frame line are included.\n\n'
            'Sheets cropped at the frame: the edge of the scan is used, without the dark border.\n\n'
            'Always look at the result. The polygon can be edited like any other layer, then used '
            'in "Warp DEM to old map".'
        )

    def initAlgorithm(self, config=None):
        self.addParameter(QgsProcessingParameterRasterLayer(self.INPUT, self.tr('Map (georeferenced)')))
        self.addParameter(QgsProcessingParameterBoolean(
            self.BEYOND, self.tr('Include map parts drawn beyond the frame'), defaultValue=True))
        self.addParameter(QgsProcessingParameterFeatureSink(self.OUTPUT, self.tr('Map frame'), POLYGONS))

    def processAlgorithm(self, parameters, context, feedback):
        layer = self.parameterAsRasterLayer(parameters, self.INPUT, context)
        if layer is None:
            raise QgsProcessingException('Invalid raster')
        path = core.layer_path(layer)
        gt, _ = core.pixel_geotransform(path)
        p = find_frame(path, self.parameterAsBool(parameters, self.BEYOND, context), feedback)
        x, y = core.apply_gt(gt, p[:, 0], p[:, 1])
        ring = [QgsPointXY(float(a), float(b)) for a, b in zip(x, y)]
        ring.append(ring[0])
        fields = QgsFields()
        fields.append(QgsField('map', QVariant.String))
        sink, dest = self.parameterAsSink(parameters, self.OUTPUT, context, fields,
                                          QgsWkbTypes.Polygon, layer.crs())
        if sink is None:
            raise QgsProcessingException('Cannot create the output layer')
        ft = QgsFeature(fields)
        ft.setGeometry(QgsGeometry.fromPolygonXY([ring]))
        ft.setAttributes([layer.name()])
        sink.addFeature(ft)
        del sink
        feedback.pushInfo('Frame polygon: {} vertices'.format(len(p)))
        return {self.OUTPUT: dest}


def read_gray(path, max_width=7000):
    """Raster as a 0..255 grey array (dark = ink), reduced to max_width.
    Returns the array and the scale from its pixels to raster pixels."""
    ds = gdal.Open(path)
    if ds is None:
        raise QgsProcessingException('Cannot open ' + path)
    W, H = ds.RasterXSize, ds.RasterYSize
    w = min(W, max_width)
    h = int(round(H * w / float(W)))

    def band(n, alg=gdal.GRIORA_Average):
        return ds.GetRasterBand(n).ReadAsArray(0, 0, W, H, buf_xsize=w, buf_ysize=h,
                                               resample_alg=alg).astype(np.float32)

    b1 = ds.GetRasterBand(1)
    table = b1.GetColorTable()
    if ds.RasterCount >= 3:
        g = 0.299 * band(1) + 0.587 * band(2) + 0.114 * band(3)
    elif table is not None:
        lut = np.zeros(65536, np.float32)
        for k in range(table.GetCount()):
            c = table.GetColorEntry(k)
            lut[k] = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]
        g = lut[band(1, gdal.GRIORA_NearestNeighbour).astype(int)]
    else:
        g = band(1)
    top = float(g.max())
    if top <= 1.0:
        g *= 255.0
    elif top > 255.0:
        g *= 255.0 / top
    ds = None
    return g, W / float(w), H / float(h)


class AutoGridGeoreference(QgsProcessingAlgorithm):
    INPUT = 'INPUT'
    SHEET = 'SHEET'
    PROJ = 'PROJ'
    POINTS = 'POINTS'
    REGISTER = 'REGISTER'
    SETPROJECT = 'SETPROJECT'
    OUTPUT = 'OUTPUT'

    def tr(self, s):
        return QCoreApplication.translate('AutoGridGeoreference', s)

    def createInstance(self):
        return AutoGridGeoreference()

    def name(self):
        return 'autogridgeoreference'

    def displayName(self):
        return self.tr('Auto-georeference 1:20 000 Lambert-Cholesky sheet')

    def icon(self):
        return QIcon(ICON)

    def shortHelpString(self):
        return self.tr(
            'For the Romanian "Planuri Directoare de Tragere" (1916-1959): finds the printed '
            '1 km grid, takes the coordinates from the sheet number and places the scan with '
            'shift/scale/rotation only. No resampling.\n\n'
            'Sheet number: 4 digits, e.g. 4667 (column x 15 km, row x 10 km). Empty = taken from '
            'the layer name.\n\n'
            'The .points file holds every measured grid intersection. Use it in "Warp DEM to old '
            'map" so the relief follows the paper distortion. Points that could not be measured '
            'are written but switched off.\n\n'
            'Datum: the shift from the historical datum to WGS84 is not documented at the source, '
            'so the sheet can be displaced by tens of metres against modern data. If you know '
            'the shift, replace +towgs84=0,0,0 in the projection.\n\n'
            'Method: own implementation of the approach described by Rus et al. (2010), '
            'Automated georeference of the 1:20 000 Romanian maps under Lambert-Cholesky '
            '(1916-1959) projection system, Acta Geod. Geoph. Hung. 45(1), 105-111.'
        )

    def flags(self):
        try:
            return super().flags() | Qgis.ProcessingAlgorithmFlag.NoThreading
        except AttributeError:
            return super().flags() | QgsProcessingAlgorithm.FlagNoThreading

    def initAlgorithm(self, config=None):
        self.addParameter(QgsProcessingParameterRasterLayer(self.INPUT, self.tr('Scanned sheet')))
        self.addParameter(QgsProcessingParameterString(
            self.SHEET, self.tr('Sheet number (empty = from layer name)'), defaultValue='', optional=True))
        self.addParameter(QgsProcessingParameterString(
            self.PROJ, self.tr('Projection (PROJ string)'), defaultValue=gridlines.LAMBERT_CHOLESKY))
        self.addParameter(QgsProcessingParameterBoolean(
            self.REGISTER, self.tr('Register CRS under User Defined'), defaultValue=True))
        self.addParameter(QgsProcessingParameterBoolean(
            self.SETPROJECT, self.tr('Set project CRS to the sheet CRS'), defaultValue=False))
        self.addParameter(QgsProcessingParameterFileDestination(
            self.POINTS, self.tr('Grid points'), fileFilter='GCP points (*.points)'))
        self.addParameter(QgsProcessingParameterRasterDestination(
            self.OUTPUT, self.tr('Georeferenced sheet (.vrt = no pixel copy)')))
        self.addOutput(QgsProcessingOutputNumber('RMS_PX', self.tr('RMS residual (pixels)')))
        self.addOutput(QgsProcessingOutputNumber('COUNT', self.tr('Measured grid points')))

    def processAlgorithm(self, parameters, context, feedback):
        layer = self.parameterAsRasterLayer(parameters, self.INPUT, context)
        if layer is None:
            raise QgsProcessingException('Invalid raster')
        src = core.layer_path(layer)
        sheet = self.parameterAsString(parameters, self.SHEET, context).strip()
        if not sheet:
            sheet = gridlines.guess_sheet(layer.name()) or \
                gridlines.guess_sheet(os.path.splitext(os.path.basename(src))[0])
            if not sheet:
                raise QgsProcessingException('Type the sheet number, e.g. 4667.')
        proj = self.parameterAsString(parameters, self.PROJ, context).strip()
        crs = QgsCoordinateReferenceSystem.fromProj(proj)
        if not crs.isValid():
            raise QgsProcessingException('Invalid projection: ' + proj)
        try:
            e0, n0 = gridlines.sheet_origin(sheet)
            feedback.pushInfo('Sheet {}: E {:.0f}-{:.0f} km, N {:.0f}-{:.0f} km'.format(
                sheet, e0 / 1000, e0 / 1000 + 15, n0 / 1000, n0 / 1000 + 10))
            gray, fx, fy = read_gray(src)
            res = gridlines.detect(gray, log=feedback.pushInfo,
                                   progress=lambda p: feedback.setProgress(p))
        except gridlines.GridError as e:
            raise QgsProcessingException(str(e))
        del gray
        col, row, ok = res['col'] * fx, res['row'] * fy, res['good']
        E, N = gridlines.node_coords(res, sheet)
        gt, _, k = gridlines.similarity(col[ok], row[ok], E[ok], N[ok])
        x, y = core.apply_gt(gt, col, row)
        err = np.hypot(x - E, y - N) / k
        rms = float(np.sqrt(np.mean(err[ok] ** 2)))
        feedback.pushInfo('')
        feedback.pushInfo('{} grid points used'.format(int(ok.sum())))
        feedback.pushInfo('Pixel size {:.3f} m, about {:.0f} dpi at 1:20 000'.format(k, 0.0254 * 20000 / k))
        feedback.pushInfo('Paper distortion left after shift/scale/rotation: RMS {:.1f} px = {:.1f} m, '
                          'max {:.1f} px = {:.1f} m'.format(rms, rms * k, float(err[ok].max()),
                                                            float(err[ok].max()) * k))
        for w in res['warnings']:
            feedback.reportError('WARNING: ' + w)

        ct = QgsCoordinateTransform(crs, QgsCoordinateReferenceSystem('EPSG:4326'),
                                    context.transformContext())
        gcps = []
        for a, b, c, d, g, e in zip(E, N, col, row, ok, err):
            q = ct.transform(QgsPointXY(float(a), float(b)))
            gcps.append(dict(lon=q.x(), lat=q.y(), col=float(c), row=float(d),
                             enabled=bool(g), res=float(e)))
        points = self.parameterAsFileOutput(parameters, self.POINTS, context)
        core.write_points(points, gcps)
        feedback.pushInfo('Points: ' + points)

        dst = self.parameterAsOutputLayer(parameters, self.OUTPUT, context)
        core.write_raster(src, dst, gt, core.proj_to_wkt(proj))
        if self.parameterAsBool(parameters, self.REGISTER, context):
            crs2, done = core.register_crs(proj, 'Lambert-Cholesky 1916-1959')
            if done:
                crs = crs2
        if self.parameterAsBool(parameters, self.SETPROJECT, context):
            QgsProject.instance().setCrs(crs)
        return {self.OUTPUT: dst, self.POINTS: points, 'RMS_PX': rms, 'COUNT': int(ok.sum())}
