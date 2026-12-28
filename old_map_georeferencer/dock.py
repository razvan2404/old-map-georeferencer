import os
import tempfile

import numpy as np
from qgis.PyQt.QtCore import Qt
from qgis.PyQt.QtGui import QColor, QFontDatabase
from qgis.PyQt.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from qgis.core import (Qgis, QgsCoordinateReferenceSystem, QgsCoordinateTransform, QgsPointXY,
                       QgsFillSymbol, QgsProcessingFeedback, QgsProject,
                       QgsRasterLayer, QgsVectorLayer)
from qgis.gui import QgsDockWidget, QgsMapLayerComboBox, QgsMapToolEmitPoint, QgsVertexMarker

from . import core, gridlines


def _e(owner, scope, name):
    """Enum lookup that works with scoped (Qt6) and flat (Qt5) enums."""
    s = getattr(owner, scope, None)
    if s is not None and hasattr(s, name):
        return getattr(s, name)
    return getattr(owner, name)


CHECKED = _e(Qt, 'CheckState', 'Checked')
UNCHECKED = _e(Qt, 'CheckState', 'Unchecked')
CHECKABLE = _e(Qt, 'ItemFlag', 'ItemIsUserCheckable')
EDITABLE = _e(Qt, 'ItemFlag', 'ItemIsEditable')
ICON_CROSS = _e(QgsVertexMarker, 'IconType', 'ICON_CROSS')
ICON_BOX = _e(QgsVertexMarker, 'IconType', 'ICON_BOX')
COLS = ['On', 'Lon', 'Lat', 'Col', 'Row', 'Res px']


class LonLatDialog(QDialog):
    def __init__(self, parent, lon, lat, col, row):
        super().__init__(parent)
        self.setWindowTitle('Graticule point')
        form = QFormLayout(self)
        form.addRow(QLabel('Pixel {:.1f}, {:.1f}'.format(col, row)))
        self.lon = QDoubleSpinBox()
        self.lon.setRange(-180.0, 180.0)
        self.lon.setDecimals(6)
        self.lon.setValue(lon)
        self.lat = QDoubleSpinBox()
        self.lat.setRange(-90.0, 90.0)
        self.lat.setDecimals(6)
        self.lat.setValue(lat)
        form.addRow('Longitude', self.lon)
        form.addRow('Latitude', self.lat)
        bb = QDialogButtonBox(_e(QDialogButtonBox, 'StandardButton', 'Ok') |
                              _e(QDialogButtonBox, 'StandardButton', 'Cancel'))
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        form.addRow(bb)
        self.lon.selectAll()
        self.lon.setFocus()

    def values(self):
        return self.lon.value(), self.lat.value()


class GeorefDock(QgsDockWidget):
    def __init__(self, iface):
        super().__init__('Old Map Georeferencer', iface.mainWindow())
        self.setObjectName('OldMapGeoreferencerDock')
        self.iface = iface
        self.canvas = iface.mapCanvas()
        self.gcps = []          # dicts: lon, lat, col, row, enabled, res
        self.markers = []
        self.best = None
        self.scan_path = None
        self.last_lonlat = (0.0, 0.0)
        self._gt = None
        self._georef = False
        self._updating = False
        self.frame_ids = {}         # raster path -> id of its frame layer
        self._pending = None        # first click of a feature point: (col, row, marker)

        self._build_ui()

        self.tool = QgsMapToolEmitPoint(self.canvas)
        self.tool.canvasClicked.connect(self.on_click)
        self.tool_feat = QgsMapToolEmitPoint(self.canvas)
        self.tool_feat.canvasClicked.connect(self.on_feature_click)
        self.canvas.mapToolSet.connect(self.on_tool_set)
        self.canvas.destinationCrsChanged.connect(self.refresh_markers)
        self.layer_combo.layerChanged.connect(self.on_layer_changed)
        self.on_layer_changed(self.layer_combo.currentLayer())

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        w = QWidget()
        v = QVBoxLayout(w)

        self.layer_combo = QgsMapLayerComboBox()
        try:
            self.layer_combo.setFilters(Qgis.LayerFilter.RasterLayer)
        except AttributeError:
            from qgis.core import QgsMapLayerProxyModel
            self.layer_combo.setFilters(QgsMapLayerProxyModel.RasterLayer)
        h = QHBoxLayout()
        h.addWidget(QLabel('Map'))
        h.addWidget(self.layer_combo, 1)
        v.addLayout(h)

        h = QHBoxLayout()
        self.btn_add = QPushButton('Add points')
        self.btn_add.setCheckable(True)
        self.btn_add.toggled.connect(self.on_add_toggled)
        self.btn_feat = QPushButton('Add feature')
        self.btn_feat.setCheckable(True)
        self.btn_feat.setToolTip('Two clicks: the feature on the scan, then its true position '
                                 '(e.g. on OpenStreetMap)')
        self.btn_feat.toggled.connect(self.on_feat_toggled)
        btn_del = QPushButton('Delete')
        btn_del.clicked.connect(self.delete_selected)
        btn_clear = QPushButton('Clear')
        btn_clear.clicked.connect(self.clear_gcps)
        for b in (self.btn_add, self.btn_feat, btn_del, btn_clear):
            h.addWidget(b)
        v.addLayout(h)

        self.table = QTableWidget(0, len(COLS))
        self.table.setHorizontalHeaderLabels(COLS)
        self.table.setSelectionBehavior(_e(QAbstractItemView, 'SelectionBehavior', 'SelectRows'))
        self.table.horizontalHeader().setSectionResizeMode(_e(QHeaderView, 'ResizeMode', 'Stretch'))
        self.table.verticalHeader().setDefaultSectionSize(22)
        self.table.itemChanged.connect(self.on_item_changed)
        self.table.itemSelectionChanged.connect(self.refresh_markers)
        self.table.cellDoubleClicked.connect(self.zoom_to_row)
        v.addWidget(self.table, 1)

        form = QFormLayout()
        self.cmb_proj = QComboBox()
        self.cmb_proj.addItems(['Auto (try all)'] + core.FAMILY_NAMES)
        self.cmb_ellps = QComboBox()
        self.cmb_ellps.addItems([e[0] for e in core.ELLIPSOIDS])
        self.chk_upright = QCheckBox('Conics: keep image unrotated')
        self.chk_upright.setChecked(True)
        form.addRow('Projection', self.cmb_proj)
        form.addRow('Ellipsoid', self.cmb_ellps)
        form.addRow(self.chk_upright)
        v.addLayout(form)

        for group in ((('Load .points', self.load_points, ''), ('Save .points', self.save_points, ''),
                       ('Auto grid…', self.auto_grid, 'Romanian 1:20 000 sheets: find the km grid')),
                      (('Fit', self.fit, 'Find the projection from the points'),
                       ('Apply…', self.apply, 'Write the georeferenced map'),
                       ('Find frame', self.find_frame, 'Outline the map itself, without title, legend '
                                                       'and margins. The polygon can be edited.'),
                       ('Warp DEM…', self.warp_dem, 'Bend a DEM to the map and clip it to the frame'))):
            h = QHBoxLayout()
            for text, slot, tip in group:
                b = QPushButton(text)
                b.setToolTip(tip)
                b.clicked.connect(slot)
                h.addWidget(b)
            v.addLayout(h)

        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumHeight(170)
        self.log.setFont(QFontDatabase.systemFont(_e(QFontDatabase, 'SystemFont', 'FixedFont')))
        v.addWidget(self.log)

        self.setWidget(w)

    def say(self, text):
        self.log.appendPlainText(text)

    def cleanup(self):
        for t in (self.tool, self.tool_feat):
            if self.canvas.mapTool() is t:
                self.canvas.unsetMapTool(t)
        self._drop_pending()
        self._clear_markers()
        for sig, slot in ((self.canvas.mapToolSet, self.on_tool_set),
                          (self.canvas.destinationCrsChanged, self.refresh_markers)):
            try:
                sig.disconnect(slot)
            except Exception:
                pass

    # ------------------------------------------------------- coordinates
    def on_layer_changed(self, layer):
        self._gt, self._georef = None, False
        if layer is not None:
            try:
                self._gt, self._georef = core.pixel_geotransform(core.layer_path(layer))
            except Exception as e:
                self.say('Cannot read raster: {}'.format(e))
            dest = self.canvas.mapSettings().destinationCrs()
            if self._gt is not None and not self._georef and layer.crs() != dest:
                # unreferenced scan: draw it in pixel space of the current canvas CRS
                layer.setCrs(dest)
                layer.triggerRepaint()
        self.refresh_markers()

    def canvas_to_pixel(self, pt):
        layer = self.layer_combo.currentLayer()
        if self._georef:
            pt = self.canvas.mapSettings().mapToLayerCoordinates(layer, pt)
        return core.invert_gt(self._gt, pt.x(), pt.y())

    def pixel_to_canvas(self, col, row):
        layer = self.layer_combo.currentLayer()
        x, y = core.apply_gt(self._gt, col, row)
        pt = QgsPointXY(x, y)
        if self._georef:
            pt = self.canvas.mapSettings().layerToMapCoordinates(layer, pt)
        return pt

    # ---------------------------------------------------------- picking
    def on_add_toggled(self, on):
        if on:
            if self.layer_combo.currentLayer() is None or self._gt is None:
                self.say('Select a raster first.')
                self.btn_add.setChecked(False)
                return
            self.canvas.setMapTool(self.tool)
        elif self.canvas.mapTool() is self.tool:
            self.canvas.unsetMapTool(self.tool)

    def on_tool_set(self, new, *args):
        for tool, btn in ((self.tool, self.btn_add), (self.tool_feat, self.btn_feat)):
            if new is not tool and btn.isChecked():
                btn.blockSignals(True)
                btn.setChecked(False)
                btn.blockSignals(False)
        if new is not self.tool_feat:
            self._drop_pending()

    def on_feat_toggled(self, on):
        if on:
            if self.layer_combo.currentLayer() is None or self._gt is None:
                self.say('Select the map first.')
                self.btn_feat.setChecked(False)
                return
            self.canvas.setMapTool(self.tool_feat)
            self.say('Feature point: click it on the scan, then click its true position.')
        else:
            if self.canvas.mapTool() is self.tool_feat:
                self.canvas.unsetMapTool(self.tool_feat)
            self._drop_pending()

    def _drop_pending(self):
        if self._pending is not None:
            self.canvas.scene().removeItem(self._pending[2])
            self._pending = None

    def on_feature_click(self, pt, button=None):
        layer = self.layer_combo.currentLayer()
        if layer is None or self._gt is None:
            return
        if self._pending is None:
            try:
                col, row = self.canvas_to_pixel(pt)
            except Exception as e:
                self.say('Cannot convert click: {}'.format(e))
                return
            m = QgsVertexMarker(self.canvas)
            m.setCenter(pt)
            m.setIconType(ICON_BOX)
            m.setIconSize(14)
            m.setPenWidth(2)
            m.setColor(QColor(255, 140, 0))
            self._pending = (col, row, m)
            self.say('  scan point set. Now click the true position.')
            return
        col, row, _ = self._pending
        try:
            ct = QgsCoordinateTransform(self.canvas.mapSettings().destinationCrs(),
                                        QgsCoordinateReferenceSystem('EPSG:4326'), QgsProject.instance())
            ll = ct.transform(pt)
        except Exception as e:
            self.say('Cannot convert click: {}'.format(e))
            return
        self._drop_pending()
        if self.scan_path is None:
            self.scan_path = core.layer_path(layer)
        self.gcps.append(dict(lon=ll.x(), lat=ll.y(), col=col, row=row, enabled=True, res=None))
        self.say('  added feature point {} ({:.4f}, {:.4f})'.format(len(self.gcps), ll.x(), ll.y()))
        self._changed()

    def on_click(self, pt, button=None):
        layer = self.layer_combo.currentLayer()
        if layer is None or self._gt is None:
            return
        try:
            col, row = self.canvas_to_pixel(pt)
        except Exception as e:
            self.say('Cannot convert click: {}'.format(e))
            return
        dlg = LonLatDialog(self, self.last_lonlat[0], self.last_lonlat[1], col, row)
        if not dlg.exec():
            return
        lon, lat = dlg.values()
        self.last_lonlat = (lon, lat)
        if self.scan_path is None:
            self.scan_path = core.layer_path(layer)
        self.gcps.append(dict(lon=lon, lat=lat, col=col, row=row, enabled=True, res=None))
        self._changed()

    def _changed(self):
        self.best = None
        self.refresh_table()
        self.refresh_markers()

    # ------------------------------------------------------------ table
    def refresh_table(self):
        self._updating = True
        self.table.setRowCount(len(self.gcps))
        for i, g in enumerate(self.gcps):
            on = QTableWidgetItem()
            on.setFlags((on.flags() | CHECKABLE) & ~EDITABLE)
            on.setCheckState(CHECKED if g['enabled'] else UNCHECKED)
            self.table.setItem(i, 0, on)
            for c, key, editable in ((1, 'lon', True), (2, 'lat', True), (3, 'col', False), (4, 'row', False)):
                it = QTableWidgetItem('{:.6f}'.format(g[key]) if editable else '{:.1f}'.format(g[key]))
                if not editable:
                    it.setFlags(it.flags() & ~EDITABLE)
                self.table.setItem(i, c, it)
            res = QTableWidgetItem('' if g['res'] is None else '{:.2f}'.format(g['res']))
            res.setFlags(res.flags() & ~EDITABLE)
            self.table.setItem(i, 5, res)
        self._updating = False

    def on_item_changed(self, item):
        if self._updating:
            return
        g = self.gcps[item.row()]
        c = item.column()
        if c == 0:
            g['enabled'] = item.checkState() == CHECKED
        elif c in (1, 2):
            key = 'lon' if c == 1 else 'lat'
            try:
                g[key] = float(item.text().replace(',', '.'))
            except ValueError:
                pass
        else:
            return
        self._changed()

    def selected_rows(self):
        return sorted({i.row() for i in self.table.selectedIndexes()})

    def delete_selected(self):
        for r in reversed(self.selected_rows()):
            del self.gcps[r]
        self._changed()

    def clear_gcps(self):
        self.gcps = []
        self.scan_path = None
        self._changed()
        self.say('GCPs cleared.')

    def zoom_to_row(self, r, c=None):
        if self._gt is None or r >= len(self.gcps):
            return
        g = self.gcps[r]
        try:
            self.canvas.setCenter(self.pixel_to_canvas(g['col'], g['row']))
            self.canvas.refresh()
        except Exception:
            pass

    # ---------------------------------------------------------- markers
    def _clear_markers(self):
        for m in self.markers:
            self.canvas.scene().removeItem(m)
        self.markers = []

    def refresh_markers(self, *args):
        self._clear_markers()
        if self._gt is None or self.layer_combo.currentLayer() is None:
            return
        sel = set(self.selected_rows())
        for i, g in enumerate(self.gcps):
            try:
                pt = self.pixel_to_canvas(g['col'], g['row'])
            except Exception:
                continue
            m = QgsVertexMarker(self.canvas)
            m.setCenter(pt)
            m.setIconType(ICON_CROSS)
            m.setPenWidth(3 if i in sel else 2)
            m.setIconSize(20 if i in sel else 14)
            if i in sel:
                m.setColor(QColor(0, 160, 255))
            elif g['enabled']:
                m.setColor(QColor(230, 30, 30))
            else:
                m.setColor(QColor(140, 140, 140))
            self.markers.append(m)

    # -------------------------------------------------------------- I/O
    def load_points(self):
        path, _ = QFileDialog.getOpenFileName(self, 'Load GCPs', '', 'GCP points (*.points)')
        if path:
            self.load_file(path)

    def load_file(self, path):
        try:
            lon, lat, col, row, en, note = core.read_points(path)
        except Exception as e:
            self.say('Load failed: {}'.format(e))
            return
        self.gcps = [dict(lon=float(a), lat=float(b), col=float(c), row=float(d), enabled=bool(e), res=None)
                     for a, b, c, d, e in zip(lon, lat, col, row, en)]
        layer = self.layer_combo.currentLayer()
        if self.scan_path is None and layer is not None:
            self.scan_path = core.layer_path(layer)
        self._changed()
        self.say('Loaded {} GCPs. {}'.format(len(self.gcps), note))

    def save_points(self):
        if not self.gcps:
            return
        default = (os.path.splitext(self.scan_path)[0] + '.points') if self.scan_path else ''
        path, _ = QFileDialog.getSaveFileName(self, 'Save GCPs', default, 'GCP points (*.points)')
        if not path:
            return
        if not path.lower().endswith('.points'):
            path += '.points'
        core.write_points(path, self.gcps)
        self.say('Saved ' + path)

    # -------------------------------------------------------------- fit
    def fit(self):
        en = [g for g in self.gcps if g['enabled']]
        if len(en) < 4:
            self.say('Need at least 4 enabled points (10+ recommended).')
            return False
        lon = np.array([g['lon'] for g in en])
        lat = np.array([g['lat'] for g in en])
        col = np.array([g['col'] for g in en])
        row = np.array([g['row'] for g in en])
        idx = self.cmb_proj.currentIndex()
        names = core.FAMILY_NAMES if idx == 0 else [core.FAMILY_NAMES[idx - 1]]
        ellps = core.ELLIPSOIDS[self.cmb_ellps.currentIndex()][1]

        QApplication.setOverrideCursor(_e(Qt, 'CursorShape', 'WaitCursor'))
        try:
            results = core.fit(names, lon, lat, col, row, ellps, self.chk_upright.isChecked(),
                               on_result=lambda r: QApplication.processEvents())
        finally:
            QApplication.restoreOverrideCursor()
        if not results:
            self.say('No projection could be fitted.')
            return False

        best = self.best = results[0]
        res = core.residuals(best,
                             np.array([g['lon'] for g in self.gcps]),
                             np.array([g['lat'] for g in self.gcps]),
                             np.array([g['col'] for g in self.gcps]),
                             np.array([g['row'] for g in self.gcps]))
        for g, e in zip(self.gcps, res):
            g['res'] = float(e)
        self.refresh_table()

        self.log.clear()
        if len(results) > 1:
            for r in results:
                self.say('{:7.2f} px  {}'.format(r['rms'], r['name']))
            self.say('')
        self.say('BEST: ' + best['name'])
        self.say('PROJ: ' + best['proj'])
        self.say('RMS {:.2f} px | rotation {:.4f} deg'.format(best['rms'], core.rotation_deg(best)))

        b = core.find_blunder(best, lon, lat, col, row, ellps, self.chk_upright.isChecked())
        if b is not None:
            gi = self.gcps.index(en[b['index']])
            self.say('')
            self.say(core.blunder_text(b, lon[b['index']], lat[b['index']], gi + 1))
            self.table.selectRow(gi)
            self.zoom_to_row(gi)
        return True

    # ------------------------------------------------------------ apply
    def apply(self):
        if self.best is None and not self.fit():
            return
        layer = self.layer_combo.currentLayer()
        src = self.scan_path or (core.layer_path(layer) if layer else None)
        if not src:
            self.say('No source raster.')
            return
        default = os.path.splitext(src)[0] + '_georef.vrt'
        dst, flt = QFileDialog.getSaveFileName(self, 'Save georeferenced map', default,
                                               'VRT, no pixel copy (*.vrt);;GeoTIFF (*.tif)')
        if not dst:
            return
        if not os.path.splitext(dst)[1]:
            dst += '.tif' if 'tif' in flt else '.vrt'
        if os.path.abspath(dst) == os.path.abspath(src):
            self.say('Output must differ from the scan.')
            return

        project = QgsProject.instance()
        for lyr in list(project.mapLayers().values()):
            try:
                if os.path.abspath(core.layer_path(lyr)) == os.path.abspath(dst):
                    project.removeMapLayer(lyr.id())
            except Exception:
                pass

        best = self.best
        try:
            core.write_raster(src, dst, core.geotransform(best['sol']), core.proj_to_wkt(best['proj']))
        except Exception as e:
            self.say('Write failed: {}'.format(e))
            return

        base = os.path.splitext(os.path.basename(src))[0]
        label = '{} [{}]'.format(base, best['spec']['proj'])
        crs, ok = core.register_crs(best['proj'], label)
        self.say(('Registered user CRS: ' if ok else 'CRS not registered, using: ') + label)
        project.setCrs(crs)

        new = QgsRasterLayer(dst, os.path.splitext(os.path.basename(dst))[0])
        if not new.isValid():
            self.say('Output written but could not be loaded: ' + dst)
            return
        new.setCrs(crs)
        project.addMapLayer(new)
        if layer is not None and layer.id() != new.id():
            node = project.layerTreeRoot().findLayer(layer.id())
            if node is not None:
                node.setItemVisibilityChecked(False)
        self.layer_combo.setLayer(new)
        self.canvas.setExtent(new.extent())
        self.canvas.refresh()
        self.say('Done: ' + dst)

    # ------------------------------------------------------------- warp
    def warp_dem(self):
        layer = self.layer_combo.currentLayer()
        if layer is None or not self._georef:
            self.say('Select the georeferenced map (output of Apply) first.')
            return
        if len([g for g in self.gcps if g['enabled']]) < 3:
            self.say('Need GCPs for the warp.')
            return
        fd, path = tempfile.mkstemp(suffix='.points', prefix='oldmap_')
        os.close(fd)
        core.write_points(path, self.gcps)
        try:
            import processing
            params = {'MAP': layer, 'GCPS': path, 'CLIP': True}
            fl = self.frame_layer(layer)
            if fl is not None:
                if fl.isEditable() and fl.isModified():
                    self.say('Save the edits of "{}" first.'.format(fl.name()))
                    return
                params['FRAME'] = fl
            processing.execAlgorithmDialog('oldmapgeoref:warpdemtomap', params)
        except Exception as e:
            self.say('Could not open the warp dialog: {}'.format(e))

    # -------------------------------------------------------- map frame
    def frame_layer(self, layer):
        """Frame polygon made for this raster, if it is still in the project."""
        lid = self.frame_ids.get(core.layer_path(layer))
        return QgsProject.instance().mapLayer(lid) if lid else None

    def find_frame(self):
        layer = self.layer_combo.currentLayer()
        if layer is None or not self._georef:
            self.say('Select the georeferenced map (output of Apply or Auto grid) first.')
            return
        src = core.layer_path(layer)
        base = os.path.splitext(src)[0] + '_frame'
        if not os.access(os.path.dirname(src) or '.', os.W_OK):
            folder = QFileDialog.getExistingDirectory(self, 'Folder for the frame polygon')
            if not folder:
                return
            base = os.path.join(folder, os.path.basename(base))
        out, n = base + '.gpkg', 1                   # never overwrite an edited frame
        while os.path.exists(out):
            n += 1
            out = '{}_{}.gpkg'.format(base, n)
        fb = QgsProcessingFeedback()
        lines = []
        fb.pushInfo = lines.append
        fb.reportError = lambda t, fatalError=False: lines.append(t)
        self.say('Looking for the map frame…')
        QApplication.processEvents()
        QApplication.setOverrideCursor(_e(Qt, 'CursorShape', 'WaitCursor'))
        try:
            import processing
            processing.run('oldmapgeoref:detectmapframe',
                           {'INPUT': layer, 'BEYOND': True, 'OUTPUT': out}, feedback=fb)
        except Exception as e:
            self.say('\n'.join(lines + ['Find frame failed: {}'.format(e)]))
            return
        finally:
            QApplication.restoreOverrideCursor()
        self.say('\n'.join(lines))
        new = QgsVectorLayer(out, os.path.splitext(os.path.basename(out))[0], 'ogr')
        if not new.isValid():
            self.say('The frame was written but could not be loaded: ' + out)
            return
        try:
            new.renderer().setSymbol(QgsFillSymbol.createSimple(
                {'style': 'no', 'outline_color': '230,0,200', 'outline_width': '0.7'}))
        except Exception:
            pass
        QgsProject.instance().addMapLayer(new)
        self.frame_ids[src] = new.id()
        self.layer_combo.setLayer(layer)
        self.say('Saved: {}\nCheck the outline. To correct it, edit the layer and save the edits.\n'
                 'Next: Warp DEM…'.format(os.path.basename(out)))

    # -------------------------------------------------------- automatic grid
    def auto_grid(self):
        """1:20 000 Lambert-Cholesky sheets: detect the km grid, then load its points."""
        layer = self.layer_combo.currentLayer()
        if layer is None:
            self.say('Select the scanned sheet first.')
            return
        src = core.layer_path(layer)
        if not os.path.isfile(src):
            self.say('The scan must be a file on disk: ' + src)
            return
        name = os.path.splitext(os.path.basename(src))[0]
        guess = gridlines.guess_sheet(layer.name()) or gridlines.guess_sheet(name)
        sheet, ok = QInputDialog.getText(self, 'Auto grid', 'Sheet number (4 digits):', text=guess)
        if not ok:
            return
        folder = os.path.dirname(src)
        if not os.access(folder, os.W_OK):
            folder = QFileDialog.getExistingDirectory(self, 'Folder for the results')
            if not folder:
                return
        base, n = os.path.join(folder, name), 1      # never overwrite earlier results
        tag = ''
        while os.path.exists(base + '_grid' + tag + '.points') or os.path.exists(base + '_georef' + tag + '.tif'):
            n += 1
            tag = '_{}'.format(n)
        points, out = base + '_grid' + tag + '.points', base + '_georef' + tag + '.tif'

        fb = QgsProcessingFeedback()
        lines = []
        fb.pushInfo = lines.append
        fb.reportError = lambda t, fatalError=False: lines.append(t)
        self.say('Looking for the grid, this takes a few seconds…')
        QApplication.processEvents()
        QApplication.setOverrideCursor(_e(Qt, 'CursorShape', 'WaitCursor'))
        try:
            import processing
            processing.run('oldmapgeoref:autogridgeoreference', {
                'INPUT': layer, 'SHEET': sheet.strip(), 'PROJ': gridlines.LAMBERT_CHOLESKY,
                'REGISTER': True, 'SETPROJECT': False, 'POINTS': points, 'OUTPUT': out}, feedback=fb)
        except Exception as e:
            self.say('\n'.join(lines + ['Auto grid failed: {}'.format(e)]))
            return
        finally:
            QApplication.restoreOverrideCursor()
        self.say('\n'.join(lines))
        self.scan_path = src
        self.load_file(points)
        with open(points, encoding='utf-8') as f:    # show the residuals as well
            rows = [t.split(',') for t in f if t[:1] not in '#m' and t.strip()]
        for g, r in zip(self.gcps, rows):
            g['res'] = float(r[7]) if g['enabled'] else None
        self.refresh_table()
        new = QgsRasterLayer(out, os.path.basename(out)[:-4])
        if new.isValid():
            QgsProject.instance().addMapLayer(new)
            self.layer_combo.setLayer(new)
        self.say('Saved next to the scan:\n  {}\n  {}\nNext: Find frame, then Warp DEM…'.format(
            os.path.basename(points), os.path.basename(out)))
