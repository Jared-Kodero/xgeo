import numpy as np
import xarray as xr

R_EARTH_KM = 6371.0
WET_MM_H = 0.1  # wet-hour threshold (Schaer et al. 2016)
ECHO_DBZ = 10.0  # minimum reflectivity of an echo (Zhang et al. 2024)
WEAK_DBZ = 15.0  # non-convective echo below this is weak echo (Feng et al. 2022)
CORE_DBZ = 55.0  # composite reflectivity that is always a core (Zhang et al. 2024)
PEAK_DBZ = 10.0  # peakedness amplitude a in a*cos(pi*Zbg/(2b)) (Feng et al. 2022)
PEAK_2B = 120.0  # 2b in the cosine; threshold 0 for Zbg >= 60 dBZ (Feng et al. 2022)
BKG_KM = 11.0  # background radius, grid spacing <= 1 km (Steiner et al. 1995)
BKG_PER_DX = 4.5  # background radius / spacing, 13.5 km at 3 km (Zhang et al. 2024)
CELL_KM = 7.0  # cell footprint beyond dilated core, spacing >= 3 km (Zhang et al. 2024)
CELL_FINE_KM = 5.0  # same, spacing < 3 km (Zhang et al. 2024)
DIL_MIN_KM = 3.0  # minimum core dilation at 3 km spacing (Zhang et al. 2024, Eq. 1)
DIL_MAX_KM = 5.0  # maximum core dilation (Zhang et al. 2024, Eq. 1)
DIL_Z0_DBZ = 25.0  # background reflectivity where dilation starts to grow (Eq. 1)
DIL_DZ_DBZ = 5.0  # background reflectivity per 0.5 km of dilation (Eq. 1)


def _disc(
    f: np.ndarray, phi: np.ndarray, dlon: float, km: float, wrap: bool
) -> np.ndarray:
    """Sum of f over the geodesic disc of radius km about each lat-lon point."""
    nlat, nlon = f.shape[-2:]
    hav, dphi, rows = np.sin(km / (2 * R_EARTH_KM)) ** 2, abs(phi[1] - phi[0]), []
    for d in range(-int(km / R_EARTH_KM / dphi), int(km / R_EARTH_KM / dphi) + 1):
        j = np.arange(max(0, -d), nlat - max(0, d))
        a = (hav - np.sin((phi[j + d] - phi[j]) / 2) ** 2) / (
            np.cos(phi[j]) * np.cos(phi[j + d])
        )
        h = 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1))) / dlon + 1e-9
        keep = a > -1e-12
        h = np.minimum(h[keep], (nlon - 1) // 2).astype(int)[:, None]
        rows.append((j[keep], (j[keep] + d)[:, None], h))
    pad = max(h.max() for *_, h in rows)
    mode = "wrap" if wrap else "constant"
    c = np.cumsum(np.pad(f, [(0, 0)] * (f.ndim - 1) + [(pad + 1, pad)], mode), -1)
    x, out = np.arange(nlon) + pad, np.zeros(f.shape)
    for j, src, h in rows:
        out[..., j, :] += c[..., src, x + 1 + h] - c[..., src, x - h]
    return out


def _classify(
    z: np.ndarray,
    zc: np.ndarray,
    phi: np.ndarray,
    dlon: float,
    wrap: bool,
    bkg_km: float,
    dil_min_km: float,
    cell_km: float,
) -> np.ndarray:
    echo = z >= ECHO_DBZ
    zbg = 10 * np.log10(
        np.maximum(
            _disc(np.where(echo, 10 ** (z / 10), 0.0), phi, dlon, bkg_km, wrap), 1e-30
        )
        / np.maximum(_disc(echo.astype(float), phi, dlon, bkg_km, wrap), 1)
    )
    thr = PEAK_DBZ * np.cos(np.pi * np.clip(zbg, 0, PEAK_2B / 2) / PEAK_2B)
    core = echo & ((z - zbg >= thr) | (zc >= CORE_DBZ))
    steps = np.ceil((zbg - DIL_Z0_DBZ) / DIL_DZ_DBZ)
    radius = np.clip(dil_min_km + 0.5 * steps, dil_min_km, DIL_MAX_KM)
    conv, cell = core.copy(), core.copy()
    for r in np.unique(radius[core]):
        src = (core & (radius == r)).astype(float)
        conv |= _disc(src, phi, dlon, r, wrap) > 0
        cell |= _disc(src, phi, dlon, r + cell_km, wrap) > 0
    return np.select(
        [echo & conv, echo & cell, z >= WEAK_DBZ, echo], [4, 3, 2, 1], 0
    ).astype(np.int8)


def classify_precip(
    ds: xr.Dataset,
    total_prec_var: str,
    refl_var: str = "base_refl",
    comp_var: str = "max_refl",
) -> xr.Dataset:
    dlat, dlon = (np.deg2rad(abs(float(ds[c].diff(c).mean()))) for c in ("lat", "lon"))
    res_km = dlat * R_EARTH_KM
    ptype = xr.apply_ufunc(
        _classify,
        ds[refl_var],
        ds[comp_var],
        input_core_dims=[["lat", "lon"], ["lat", "lon"]],
        output_core_dims=[["lat", "lon"]],
        dask="parallelized",
        output_dtypes=[np.int8],
        kwargs={
            "phi": np.deg2rad(ds.lat.values),
            "dlon": dlon,
            "wrap": bool(np.isclose(dlon * ds.sizes["lon"], 2 * np.pi)),
            "bkg_km": max(BKG_KM, BKG_PER_DX * res_km),
            "dil_min_km": max(res_km, float(np.clip(2 * res_km, 1.0, DIL_MIN_KM))),
            "cell_km": CELL_FINE_KM if res_km < 3 else CELL_KM,
        },
    ).assign_attrs(
        flag_values=np.arange(5, dtype=np.int8),
        flag_meanings="no_echo weak_echo stratiform convective_fringe convective",
        grid_spacing_km=res_km,
    )
    pr = ds[total_prec_var].where(ds[total_prec_var] >= WET_MM_H, 0.0)
    return ds.assign(
        ptype=ptype,
        conv_pr=pr.where(ptype == 4, 0.0),
        frg_pr=pr.where(ptype == 3, 0.0),
        str_pr=pr.where(ptype == 2, 0.0),
    )
