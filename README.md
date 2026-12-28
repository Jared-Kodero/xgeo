# xgeo

Xarray tools for climate data: Cartopy maps, regridding, statistics, colormaps, preprocessing and memory-mapped storage. Everything is available through the `.xgeo` accessor. MPI message passing is available in `xgeo.mpi`.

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
t2m.xgeo.geoplot(col="time", col_wrap=3)  # facets
t2m.xgeo.animate(dim="time", vmin=250, vmax=310)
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
xg.plot.set_options(map_theme="ncl")  # until changed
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
plot.add.contour(
    t2m, levels=5, clabel=xg.plot.ContourLabels(fmt="%.0f")
).add.grid_boundary()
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

### 3D plots

`xg.plot.plot3d` volume renders a field with PyVista and saves a PNG; `xg.plot.animate3d` renders one frame per time step and saves an MP4 (needs `ffmpeg`). Install with `pip install pyvista`; a headless Linux node needs EGL or OSMesa, no display.

```python
mapping = {"x": "lon", "y": "lat", "z": "level", "c": "w"}
style = dict(
    threshold=[
        xg.plot.Threshold("ascent", hi=-1.0, cmap="Reds_r", gamma=0.8),
        xg.plot.Threshold("descent", lo=0.7, cmap="Blues", opacity=0.55),
    ],
    clim=(-6, 3),
uv = ds.sel(level=[850, 250])
quiver = xg.plot.VectorField(uv.u, uv.v, subsample=4)

xg.plot.plot3d(
    ds.isel(time=0), mapping, "storm.png", quiver=quiver.isel(time=0), **style
)
xg.plot.animate3d(ds, mapping, "storm.mp4", quiver=quiver, **style)
```

`quiver` takes `(u, v)` or a `VectorField`, as `vectors` does in `geoplot`; arrows are drawn on the levels present in `u` and `v`, and the colorbar label comes from their `long_name` and `units` (`key_units` overrides). The label of `c` also comes from its attributes, unless `units` or `colorbar_label` is passed. `view` is (elevation, azimuth) in degrees and `spin` is the total rotation over the animation. Set `opacity` (0 to 1) on each `Threshold` to see through that range or hide it. `plot3d` displays the image inline in Jupyter. Map lines take the same `features=xg.plot.MapFeatures(...)` as `geoplot`, and 0 to 360 longitudes are wrapped automatically. Use `geographic=False` when x and y are not longitude and latitude.

### Tests

The tests are plain Python scripts and run headless. ERA5 is downloaded with your `~/.cdsapirc` to the system temp directory and reused.

```bash
pip install -e ".[dev]"
python tests/test_plot3d.py
python tests/test_geoplot.py
python tests/test_animate.py
python tests/test_style.py
```

## Geospatial and statistical tools

```python
ds.xgeo.regrid(target_grid, method="bilinear")
ds.xgeo.regrid(1.0, method="conservative")  # 1 degree grid
ds_2d.xgeo.regrid(
    0.25, lat="lat", lon="lon", lat_b="lat_b", lon_b="lon_b"
)  # curvilinear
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

Serial NetCDF I/O uses Xarray directly (`ds.to_netcdf(...)`). For message passing between MPI ranks use `xgeo.mpi`, described below. It does not perform parallel I/O.

## MPI

`xgeo.mpi` calls the MPI library already provided by a host module or a container through `ctypes`. Nothing is compiled or installed, and `mpi4py` is not required. Load the module, or enter the container, and launch with its `mpiexec`, or with `srun` (`--mpi=pmix` for Open MPI, `--mpi=pmi2` for MPICH and MVAPICH):

```python
from xgeo import mpi as MPI

comm = MPI.COMM_WORLD
comm.Allreduce(local, total, op=MPI.SUM)
```

The interface follows `mpi4py` for the following:

- Point-to-point: `Send`, `Recv`, `Sendrecv`, `Isend`, `Irecv`, `Probe`, `Iprobe` and their object forms.
- Collectives: `Barrier`, `Bcast`, `Gather`, `Scatter`, `Allgather`, `Alltoall` and the vector forms, which take `[buffer, counts]` or `[buffer, (counts, displs)]`. Object forms cover `bcast`, `gather`, `allgather`, `scatter` and `alltoall`.
- Reductions: `Reduce`, `Allreduce`, `Iallreduce`, `Scan`, `Exscan`, `reduce` and `allreduce` over integer, boolean, real and complex buffers, with `IN_PLACE`.
- Communicators: `Split`, `Dup` and `Free`.
- Errors: `MPI.Exception` with `Get_error_class` and the `MPI.ERR_*` constants.

It differs from `mpi4py` as follows:

- Datatypes are read from the buffer. `[buffer, datatype]` specifications, derived datatypes and `float16` reductions are not provided.
- Operations such as `MPI.SUM` are strings, and user-defined operations are not provided.
- Call MPI from the main thread only.
- Buffers must be contiguous and must not overlap. Undersized receive buffers raise an error.
- One-sided communication and parallel file I/O are not provided. Parallel NetCDF output through `netCDF4` requires `mpi4py`.
- `datetime64` and `timedelta64` buffers are sent as `int64`. All ranks must use the same unit.

The library is found beside `mpiexec`, `mpirun` or `mpicc` on `PATH`. Set `MPI_LIB` to the library path to override the search, for example when the conda environment contains its own MPI.

Ranks check that they agree on each collective. Set `MPI_CHECK=0` on all ranks to skip this, which is faster and matches `mpi4py` behaviour.

An uncaught exception aborts all ranks. As with `mpi4py`, `sys.exit` on one rank can leave the others waiting, so call `MPI.COMM_WORLD.Abort(code)` to fail a job deliberately.

Size receive buffers exactly. As with `mpi4py`, a larger buffer is accepted, and its unused elements are not guaranteed to be preserved on every MPI library.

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
| `xgeo.mpi` | MPI message passing with the system or container library |
| `xgeo.core.classify_precip` | convective and stratiform precipitation separation from `pr` and `max_refl` on a regular `lat`/`lon` grid (Steiner et al. 1995; Zhang et al. 2024); import directly, not lazily exported |

Distributed under the [MIT License](LICENSE).
