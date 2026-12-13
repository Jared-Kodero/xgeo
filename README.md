# xgeo

Xarray tools for climate data: Cartopy maps, regridding, statistics, colormaps, preprocessing and memory-mapped storage. Everything is available through the `.xgeo` accessor. MPI arrays and parallel NetCDF I/O live in the separate `xrmpi` package.

## Installation

Requires Python 3.14 or newer.

```bash
python -m pip install xgeo
python -m pip install "xgeo[regrid]"   # adds xesmf
```

From a clone (the Conda spec also installs `ffmpeg` for animations and `xesmf`):

```bash
conda env create -n xgeo -f env/env.yaml
conda activate xgeo
python -m pip install --no-deps -e .
```

See [`env/README.md`](env/README.md) for updates and notebook kernels.

## Plotting

```python
import xarray as xr
import xgeo as xg

t2m = xr.open_dataset("climate.nc")["t2m"]

t2m.xgeo.geoplot(method="contourf", cmap=xg.cmaps.temp_div(), levels=21)
t2m.xgeo.geoplot(col="time", col_wrap=3)      # facets
t2m.xgeo.animate(dim="time")
```

`xg.plot.geoplot(t2m, ...)` is the functional form. Common options (`method`, `cmap`, `vmin`, `vmax`, `levels`, `projection`, `colorbar`, `colorbar_label`, `colorbar_orientation`) are plain keywords. If `projection` is omitted, it is chosen from the data extent.

Facets share axis limits. On `PlateCarree` and `Mercator` maps, only the outer panels get tick labels; set `sharex=False` or `sharey=False` to label every panel.

### Option groups

Less common settings are frozen dataclasses exported from `xg.plot`. Pass an instance, `None`, or `True` where a default exists (`hillshade=True`, `map_ticks=True`, `clabel=True`). Dictionaries raise `TypeError`.

| Keyword | Class | Controls |
| --- | --- | --- |
| `features` | `MapFeatures` | coastlines, borders, states, ocean, land, lakes, rivers, extent, grid boundary |
| `map_ticks` | `MapTicks` | tick bins, minor ticks and intervals (`xminor`, `yminor`), gridlines, label placement |
| `colorbar_style` | `ColorbarStyle` | thickness, padding, tick thinning, formatter |
| `clabel` | `ContourLabels` | contour label format and placement |
| `hillshade` | `Hillshade` | sun angle, exaggeration, relief method and opacity |
| `significance` | `Significance` | stippling or hatching where `pvalues < level` |
| `vectors` | `VectorField` | quiver arrows, key and magnitude colormap |

`Significance` and `VectorField` also carry data (p-values, vector components). All fields are keyword-only and documented in the docstrings.

Unset fields never override a lower layer. Values resolve in this order, later wins: field defaults, map theme, `set_options`, the plotting call. An explicit `None` is a value that selects the callee default.

```python
t2m.xgeo.geoplot(
    features=xg.plot.MapFeatures(states=False, lakes=True),
    map_ticks=xg.plot.MapTicks(xbins=4),
    colorbar_style=xg.plot.ColorbarStyle(thickness=0.03),
    significance=xg.plot.Significance(pvalues=pval, level=0.05, hatch="///"),
    vectors=xg.plot.VectorField(u=u10, v=v10, subsample=(4, 4)),
)
```

### Standing options

```python
xg.plot.set_options(map_theme="ncl")                  # until changed
with xg.plot.set_options(map_theme="gmt", rc={"font.family": "serif"}):
    xg.plot.geoplot(t2m)
xg.plot.get_options()
```

| Option | Value |
| --- | --- |
| `map_theme` | `"default"`, `"ncl"`, `"ferret"`, `"grads"`, `"gmt"` or a `MapTheme` |
| `features`, `colorbar_style`, `map_ticks` | default option instances |
| `rc` | Matplotlib rc parameters, applied while a plot is built; they override the theme |

### Overlays

`GeoPlot.add` draws on every panel, records the layers in `GeoPlot.layers` and can be chained.

```python
plot = t2m.xgeo.geoplot(method="pcolormesh")
plot.add.contour(t2m, levels=5, clabel=xg.plot.ContourLabels(fmt="%.0f")).add.grid_boundary()
```

Available: `plot`, `pcolormesh`, `contourf`, `contour`, `imshow`, `scatter`, `quiver`, `significance`, `colorbar`, `grid_boundary`.

### Hillshade

```python
topo.xgeo.geoplot(hillshade=True, cmap="terrain", robust=True)
topo.xgeo.geoplot(hillshade=xg.plot.Hillshade(azimuth=270, altitude=35, vert_exag=2))
```

The default sun is at azimuth 315 and altitude 45 degrees. With `spacing="auto"`, degree grids are converted to metres and the elevation is assumed to be in metres. Other grids fall back to unit spacing, so pass `spacing=(dx, dy)` for correct shading. `compute_hillshade` and `hillshade_spacing` in `xgeo.viz.draw` give the array directly.

### Layout

| Module | Contents |
| --- | --- |
| [`viz/plot.py`](viz/plot.py) | public facade: re-exports every name below |
| [`viz/geoplot.py`](viz/geoplot.py) | `GeoPlot` and `geoplot` |
| [`viz/animate.py`](viz/animate.py) | `Animate` and `animate` |
| [`viz/options.py`](viz/options.py) | `Option`, `Layer` and the option groups (`Hillshade`, `ContourLabels`, `MapTicks`, `ColorbarStyle`, `MapFeatures`) |
| [`viz/theme.py`](viz/theme.py) | `Theme`, `MapTheme` presets, `set_options`, `get_options`, interactive backend |
| [`viz/draw.py`](viz/draw.py) | `plot_field`, `Field` layer, hillshading, projection, figure and facet layout, map ticks and features |
| [`viz/overlays.py`](viz/overlays.py) | `VectorField`, `Significance`, `GridBoundary` layers and their drawing functions |
| [`viz/colorbar.py`](viz/colorbar.py) | `colorbar` and color-mapping parameters |
| [`viz/utils.py`](viz/utils.py) | input normalization and small shared helpers |
| [`viz/cmaps.py`](viz/cmaps.py) | IPCC, Matplotlib and cmocean palettes |

### 3D plots and storm structure

`xg.plot.plot3d(da, mapping, kind)` draws with Matplotlib 3D and returns `(fig, ax, artist)`, so the axes stay fully editable. `kind="volume"` renders a translucent volume whose opacity grows with the strength of the value.

```python
fig, ax, _ = xg.plot.plot3d(
    w, {"x": "lon", "y": "lat", "z": "level", "c": w.name}, "volume",
    alpha=(0.15, 0.85), opacity=0.7, s=6, upsample=2,
    threshold=[
        xg.plot.Threshold("high", lo=0.3, cmap="Reds", vmin=0),
        xg.plot.Threshold("low", hi=-0.3, cmap="Blues_r", vmax=0),
    ],
)
```

`kind="isosurface"` draws surfaces of constant value, for example a vortex, updraft or reflectivity boundary, with `levels` or the bounds of each `Threshold`.

```python
xg.plot.plot3d(dbz, {"x": "x", "y": "y", "z": "z", "c": dbz.name}, "isosurface",
               levels=[20, 40, 55], cmap="turbo", vmin=0, vmax=70)
```

Sparse data can be interpolated before plotting, with the step given in the units of each coordinate:

```python
xg.plot.plot3d(w, mapping, "scatter", threshold=groups,
               interpolate=True, interp_step=(0.05, 0.05, 25))  # lon, lat, hPa
```

`kind="particles"` renders a cloud-like body with self-shadowing. Each range may name its own variable, such as cloud water and rain water. `shadow=0` turns the shading off.

```python
layers = [Threshold("cloud", lo=1e-4, cmap="Greys"), Threshold("rain", c="qr", lo=1e-3, cmap="Blues")]
xg.plot.plot3d(qc, mapping, "particles", threshold=layers)  # qr is a coordinate of qc
```

`threshold` is a list of `xg.plot.Threshold`. Each has a `name` and keeps `lo <= value < hi` of the variable mapped to `c`; ranges work for any variable.

The camera is set with `view=(elev, azim, roll)`, `zoom` and `proj_type`, or later with `ax.view_init`. In Jupyter, `interactive=True` (needs `ipympl`) lets you rotate the figure with the mouse.

`xg.plot.animate3d` renders the same plot to an MP4 (needs `ffmpeg`), with color and axis limits fixed across frames.

```python
xg.plot.animate3d(
    w_time, {"x": "lon", "y": "lat", "z": "level", "c": w_time.name}, "volume",
    dim="time", spin=60, fps=4, outfile="storm.mp4",
    threshold=groups,
)
```

## Geospatial and statistical tools

```python
ds.xgeo.regrid(target_grid, method="bilinear")
ds.xgeo.regrid(1.0, method="conservative")               # 1 degree grid
ds_2d.xgeo.regrid(0.25, lat="lat", lon="lon", lat_b="lat_b", lon_b="lon_b")   # curvilinear
ds.xgeo.wrap_lon(convention="-180/180")
ds.xgeo.add_local_solar_time()
ds["t2m"].xgeo.trends(dim="time")
ds["t2m"].xgeo.corr(other, dim="time")
```

`regrid` needs `xesmf`. The target is a grid with 1D `lat` and `lon` or a resolution in degrees. Giving both `lat_b` and `lon_b` marks the source as curvilinear, with corner `(ny + 1, nx + 1)` or CF `(ny, nx, 4)` bounds. The output is always a 1D latitude-longitude grid. Functional versions are in `xgeo.xr_utils` (`regrid`, `mask`, `fillgaps`, `sel_transect`, `wrap_lon`, `add_cyclic_point`, `add_local_solar_time`) and `xgeo.stats`.

## Storage

XNpy stores NumPy, pandas and Xarray objects as `.npy` files with a JSON manifest, and reads them memory-mapped.

```python
xg.xnpy.save(ds, "run_001")
ds = xg.xnpy.open_dataset("run_001")
```

Serial NetCDF I/O uses Xarray directly (`ds.to_netcdf(...)`). For parallel I/O use `xrmpi`, which xgeo does not import.

## Namespaces

| Namespace | Purpose |
| --- | --- |
| `xgeo.plot` | Cartopy plotting |
| `xgeo.stats` | trends, correlations, significance tests |
| `xgeo.cmaps` | colormaps |
| `xgeo.xr_utils` | regridding, masking, gap filling, transects, longitude wrapping, local solar time |
| `xgeo.xnpy` | memory-mapped storage (`save`, `open_dataset`, `open_dataframe`, `load_array`) |
| `xgeo.preprocess` | ERA5, IMERG, CMORPH and GPCP preprocessing |
| `xgeo.grib_io` | GRIB input and output |
| `xgeo.core.classify_precip` | convective and stratiform precipitation separation from `pr` and `max_refl` on a regular `lat`/`lon` grid (Steiner et al. 1995; Zhang et al. 2024); import directly, not lazily exported |

Distributed under the [MIT License](LICENSE).
