# Old Map Georeferencer

A QGIS plugin that georeferences old maps **in their own projection**, without resampling the scan.

*Versiunea în română este [mai jos](#în-română).*

![Sheet 4371 Piatra, 1:20 000, over the present-day map](images/piatra.jpg)

*Sheet 4371 Piatra, 1:20 000 (Institutul Geografic Militar, 1917, via Wikimedia Commons), over © OpenStreetMap contributors.*

## What it does

- **Fits the map projection.** You click graticule intersections and enter their longitude and latitude. The plugin tests 14 projection families (conic, azimuthal, polyconic, Bonne and others) and solves their parameters.
- **Keeps the scan intact.** The image is placed with shift, scale and rotation only. Lettering, frame and lines stay straight.
- **Warps the DEM instead of the map.** Paper folds, shrinkage and drawing errors are transferred to the elevation model, so relief lines up with the printed coastlines and rivers. Useful for 3D rendering in Blender.
- **Finds the map on the sheet.** The frame is detected and turned into an editable polygon, without title, legend, margins and dark scan borders. The relief is clipped to it, so everything outside stays flat.
- **Finds the grid by itself** on Romanian 1:20 000 *Planuri Directoare de Tragere* (Lambert-Cholesky). Coordinates come from the sheet number.

The four tools are also available in the Processing Toolbox.

## Installation

1. Download `old_map_georeferencer.zip` from the **Releases** page. Do not use the green *Code > Download ZIP* button, because that archive has a different structure.
2. In QGIS open *Plugins > Manage and Install Plugins... > Install from ZIP* and choose the file.
3. The plugin is experimental. If it is not listed, turn on *Show also experimental plugins* in *Settings*.

Requires QGIS 3.22 or newer. Tested on QGIS 3.44, macOS.

## Use

![The plugin panel in QGIS](images/panel.jpg)

### A map with a graticule

1. Load the scan and select it in **Map**.
2. Press **Add points**, click the intersections of meridians and parallels, and type the coordinates. Cover the whole sheet, margins included.
3. If graticule points are too few, use **Add feature**: click a feature on the scan, then its true position.
4. Press **Fit** with *Auto (try all)*. The log ranks the projections by error and points out suspicious points.
5. Press **Apply...** to write the georeferenced map.
6. Press **Find frame** to outline the map itself. Look at the polygon; if a side is wrong, edit the layer and save the edits.
7. Press **Warp DEM...** to get a DEM on the same pixel grid as the scan, as 32-bit GeoTIFF and, optionally, 16-bit PNG. The relief is clipped to the frame. If you skip step 6, the frame is detected during this step.

*Outside the frame* sets the height of the margins: 0 m, or 0 m with the relief lowered to its lowest point, so a mountain map does not stand on a pedestal.

`Save .points` writes a file that the QGIS Georeferencer can also read.

### A Romanian 1:20 000 sheet

Press **Auto grid...** and enter the four-digit sheet number, for example `4371`. On that sheet the plugin measured 130 of 176 grid intersections in about 8 seconds, with an RMS of 6 pixels (10 m on the ground).

## Known limits

- The datum shift of the Lambert-Cholesky sheets is not documented at the source. A sheet can be displaced by tens of metres against modern data. If you know the shift, replace `+towgs84=0,0,0` in the projection.
- The best-fitting projection is not always the one used by the original cartographers. Several families can give almost the same error on a small area.
- Maps without a graticule or a known grid need identifiable features and give weaker results.

- Frame detection needs straight frame lines or a scan cropped at the frame. Round maps, maps without a frame and photographs taken at an angle need a polygon drawn by hand.

## Method and credits

Automatic grid detection is an independent implementation of the approach described in:

> Rus, I., Balint, C., Crăciunescu, V., Constantinescu, S., Ovejanu, I., Bartos-Elekes, Zs. (2010). Automated georeference of the 1:20 000 Romanian maps under Lambert-Cholesky (1916-1959) projection system. *Acta Geodaetica et Geophysica Hungarica*, 45(1), 105-111. https://doi.org/10.1556/AGeod.45.2010.1.15

Projection parameters: [geo-spatial.org](https://www.geo-spatial.org/).

Author: Răzvan Dogaru. The code was written with the help of an AI assistant, following the author's method and tests.

## License

[GNU General Public License](LICENSE), version 2 or any later version, the same as QGIS. The map images keep the terms of their sources.

---

## În română

Plugin QGIS care georeferențiază hărți vechi **în proiecția lor originală**, fără să deformeze scanarea.

- **Găsește proiecția.** Dai clic pe intersecțiile dintre meridiane și paralele și scrii coordonatele. Pluginul încearcă 14 familii de proiecții și le calculează parametrii.
- **Păstrează harta neatinsă.** Scanarea este doar deplasată, scalată și rotită.
- **Deformează relieful, nu harta.** Modelul de altitudini se potrivește după desenul vechi, util pentru randări 3D în Blender.
- **Găsește cadrul hărții.** Titlul, legenda și marginile sunt lăsate deoparte, iar relieful este decupat automat după harta propriu-zisă. Poligonul poate fi corectat.
- **Recunoaște singur caroiajul** Planurilor Directoare de Tragere 1:20.000, pornind de la numărul foii.

**Instalare:** descarcă `old_map_georeferencer.zip` din pagina **Releases**, apoi în QGIS alege *Plugins > Manage and Install Plugins... > Install from ZIP*.
