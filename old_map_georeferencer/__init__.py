def classFactory(iface):
    from .plugin import OldMapGeoreferencerPlugin
    return OldMapGeoreferencerPlugin(iface)
