import os

from qgis.PyQt.QtGui import QIcon
from qgis.PyQt.QtWidgets import QAction
from qgis.core import QgsApplication

from .provider import OldMapProvider

ICON = os.path.join(os.path.dirname(__file__), 'icon.svg')
MENU = '&Old Map Georeferencer'


class OldMapGeoreferencerPlugin:
    def __init__(self, iface):
        self.iface = iface
        self.provider = None
        self.action = None
        self.dock = None

    def initProcessing(self):
        self.provider = OldMapProvider()
        QgsApplication.processingRegistry().addProvider(self.provider)

    def initGui(self):
        self.initProcessing()
        self.action = QAction(QIcon(ICON), 'Old Map Georeferencer', self.iface.mainWindow())
        self.action.setCheckable(True)
        self.action.toggled.connect(self.toggle_dock)
        self.iface.addToolBarIcon(self.action)
        self.iface.addPluginToRasterMenu(MENU, self.action)

    def toggle_dock(self, on):
        if self.dock is None:
            from .dock import GeorefDock
            self.dock = GeorefDock(self.iface)
            self.iface.addDockWidget(_right_area(), self.dock)
            self.dock.visibilityChanged.connect(self._dock_visibility)
        self.dock.setVisible(on)

    def _dock_visibility(self, visible):
        if self.action.isChecked() != visible:
            self.action.blockSignals(True)
            self.action.setChecked(visible)
            self.action.blockSignals(False)

    def unload(self):
        if self.dock is not None:
            self.dock.cleanup()
            self.iface.removeDockWidget(self.dock)
            self.dock.deleteLater()
            self.dock = None
        if self.action is not None:
            self.iface.removePluginRasterMenu(MENU, self.action)
            self.iface.removeToolBarIcon(self.action)
            self.action = None
        if self.provider is not None:
            QgsApplication.processingRegistry().removeProvider(self.provider)
            self.provider = None


def _right_area():
    from qgis.PyQt.QtCore import Qt
    s = getattr(Qt, 'DockWidgetArea', None)
    return s.RightDockWidgetArea if s is not None and hasattr(s, 'RightDockWidgetArea') else Qt.RightDockWidgetArea
