import metpy.calc as mpcalc
import numpy as np
import xarray as xr
from metpy.constants import earth_avg_radius, earth_gravity
from metpy.units import units

g = earth_gravity.m
R_earth_m = earth_avg_radius.m


def moisture_transport(
    ds: xr.Dataset, q: str, u: str, v: str, plev: str, ps: str
) -> xr.Dataset:
    """
    Compute integrated vapor transport (IVT) and its convergence (VIMFC).

    IVT is the pressure integral of (qu, qv) divided by g, evaluated with the
    trapezoidal rule. Layers are clipped at surface pressure. VIMFC is the negative
    horizontal divergence of IVT in spherical coordinates, using finite differences.

    Parameters
    ----------
    ds : xr.Dataset
        Data on pressure levels with `lat` and `lon` dimension coordinates in degrees.
    q : str
        Name of specific humidity (kg kg-1) in input dataset.
    u : str
        Name of zonal wind (m s-1) in input dataset.
    v : str
        Name of meridional wind (m s-1) in input dataset.
    plev : str
        Name of the pressure level dimension (hPa) in input dataset.
    ps : str
        Name of surface pressure (Pa) in input dataset.

    Returns
    -------
    xr.Dataset
        New dataset containing `ivtu`, `ivtv`, `ivt` (kg m-1 s-1) and `vimfc`
        (kg m-2 s-1).

    Raises
    ------
    KeyError
        If a required variable or dimension is missing.
    """
    # Sort by descending pressure (bottom to top)
    ds = ds.sortby(plev, ascending=False)

    # Convert plev from hPa to Pa (ps is in Pa)
    plev_Pa = ds[plev] * 100.0

    # Extract top and bottom boundaries for layers using shift
    upper = {plev: slice(1, None)}
    p_top = plev_Pa.isel(upper)
    p_bottom = plev_Pa.shift({plev: 1}).isel(upper)

    q_top = ds[q].isel(upper)
    u_top = ds[u].isel(upper)
    v_top = ds[v].isel(upper)

    q_bottom = ds[q].shift({plev: 1}).isel(upper)
    u_bottom = ds[u].shift({plev: 1}).isel(upper)
    v_bottom = ds[v].shift({plev: 1}).isel(upper)

    # Pressure thickness with surface clipping (partial layers)
    dp = (np.minimum(p_bottom, ds[ps]) - p_top).clip(min=0)

    # Layer-mean moisture flux (trapezoidal integration)
    qu = 0.5 * (q_bottom * u_bottom + q_top * u_top)
    qv = 0.5 * (q_bottom * v_bottom + q_top * v_top)

    ivtu = (qu * dp).sum(dim=plev) / g
    ivtv = (qv * dp).sum(dim=plev) / g

    ivtu = ivtu.astype(ds[q].dtype)
    ivtv = ivtv.astype(ds[q].dtype)

    # Magnitude of integrated vapor transport
    ivt = (ivtu**2 + ivtv**2) ** 0.5
    ivt = ivt.astype(ds[q].dtype)

    ivtu.name = "ivtu"
    ivtv.name = "ivtv"
    ivt.name = "ivt"

    for var in [ivtu, ivtv, ivt]:
        var.attrs = {}
        var.attrs["units"] = "kg m-1 s-1"

    ivtu.attrs["long_name"] = "Integrated vapor transport zonal component"
    ivtv.attrs["long_name"] = "Integrated vapor transport meridional component"
    ivt.attrs["long_name"] = "Integrated vapor transport magnitude"

    # Moisture Flux Convergence (VIMFC) calculation
    lat_rad = np.deg2rad(ds["lat"])
    lon_rad = np.deg2rad(ds["lon"])
    coslat = np.cos(lat_rad).clip(min=1e-6)

    ivtu_rad = ivtu.assign_coords(lat=lat_rad, lon=lon_rad)
    ivtv_rad = ivtv.assign_coords(lat=lat_rad, lon=lon_rad)

    d_ivtu_dlon = ivtu_rad.differentiate("lon")
    coslat_rad = coslat.assign_coords(lat=lat_rad)
    v_coslat = ivtv_rad * coslat_rad
    d_vcoslat_dlat = v_coslat.differentiate("lat")

    vimfc = -(d_ivtu_dlon + d_vcoslat_dlat) / (R_earth_m * coslat_rad)

    vimfc = vimfc.assign_coords(lat=ds["lat"], lon=ds["lon"])
    vimfc = vimfc.astype(ds[q].dtype)

    vimfc.name = "vimfc"
    vimfc.attrs["units"] = "kg m-2 s-1"
    vimfc.attrs["short_name"] = "vimfc"
    vimfc.attrs["long_name"] = "Vertically Integrated Moisture Flux Convergence"

    return xr.Dataset({"ivtu": ivtu, "ivtv": ivtv, "ivt": ivt, "vimfc": vimfc})


def calc_bulk_richardson(ds: xr.Dataset, cape: str, shear06: str) -> xr.DataArray:
    """
    Compute the bulk Richardson number, CAPE / (0.5 * shear06**2).

    Values are clipped to [0, 100].

    Parameters
    ----------
    ds : xr.Dataset
        Input data.
    cape : str
        Name of CAPE (J kg-1) in input dataset.
    shear06 : str
        Name of 0-6 km shear magnitude (m s-1) in input dataset.

    Returns
    -------
    xr.DataArray
        New array named `brn`.

    Raises
    ------
    KeyError
        If a required variable or dimension is missing.
    """
    brn = ds[cape] / (0.5 * ds[shear06] ** 2)
    brn = brn.clip(0, 100)
    dtype = np.result_type(ds[cape].dtype, ds[shear06].dtype, np.float32)
    brn = brn.astype(dtype)
    brn.attrs["units"] = "dimensionless"
    brn.attrs["long_name"] = "Bulk Richardson number"

    return brn.rename("brn")


def mse(ds: xr.Dataset, t: str, q: str, h: str) -> xr.DataArray:
    """
    Compute moist static energy (kJ kg-1) using MetPy.

    Parameters
    ----------
    ds : xr.Dataset
        Input data.
    t : str
        Name of temperature (K) in input dataset.
    q : str
        Name of specific humidity (kg kg-1) in input dataset.
    h : str
        Name of geopotential height (m) in input dataset.

    Returns
    -------
    xr.DataArray
        New array named `mse`.

    Raises
    ------
    KeyError
        If a required variable or dimension is missing.
    """
    mse = mpcalc.moist_static_energy(
        ds[h] * units.meter, ds[t] * units.degK, ds[q] * 1000 * units("g/kg")
    )
    mse = mse.metpy.dequantify()
    mse = mse.astype(ds[t].dtype)

    mse.name = "mse"
    mse.attrs["units"] = "kJ/kg"
    mse.attrs["short_name"] = "mse"
    mse.attrs["long_name"] = "Moist Static Energy"

    return mse


def evaporative_fraction(ds: xr.Dataset, shtfl: str, lhtfl: str) -> xr.DataArray:
    """
    Compute the evaporative fraction, LH / (LH + SH).

    A small constant (1e-6) is added to the denominator. Values are clipped to
    [0, 1].

    Parameters
    ----------
    ds : xr.Dataset
        Input data.
    shtfl : str
        Name of sensible heat flux (W m-2) in input dataset.
    lhtfl : str
        Name of latent heat flux (W m-2) in input dataset,
        with the same sign convention as `shtfl`.

    Returns
    -------
    xr.DataArray
        New array named `evf`.

    Raises
    ------
    KeyError
        If a required variable or dimension is missing.
    """
    epsilon = 1e-6
    evf = ds[lhtfl] / ((ds[lhtfl] + ds[shtfl]) + epsilon)
    evf = evf.clip(0, 1)
    evf = evf.astype(ds[shtfl].dtype)
    evf.attrs["units"] = "dimensionless"
    evf.attrs["long_name"] = "Evaporative Fraction"
    return evf.rename("evf")


def vpd2m(ds: xr.Dataset, t2m: str, dpt2m: str) -> xr.DataArray:
    """
    Compute the 2 m vapor pressure deficit (hPa) using MetPy.

    Negative values are clipped to zero.

    Parameters
    ----------
    ds : xr.Dataset
        Input data.
    t2m : str
        Name of 2 m temperature (K) in input dataset.
    dpt2m : str
        Name of 2 m dew point temperature (K) in input dataset.

    Returns
    -------
    xr.DataArray
        New array named `vpd2m`.

    Raises
    ------
    KeyError
        If a required variable or dimension is missing.
    """
    es = mpcalc.saturation_vapor_pressure(ds[t2m] * units.kelvin).metpy.convert_units(
        "hPa"
    )
    e = mpcalc.saturation_vapor_pressure(ds[dpt2m] * units.kelvin).metpy.convert_units(
        "hPa"
    )

    es = es.metpy.dequantify()
    e = e.metpy.dequantify()

    vpd2m = es - e
    vpd2m = vpd2m.astype(ds[t2m].dtype)
    vpd2m = vpd2m.clip(min=0.0)
    vpd2m.attrs["units"] = "hPa"
    vpd2m.attrs["long_name"] = "2 meter vapor pressure deficit"

    return vpd2m.rename("vpd2m")
