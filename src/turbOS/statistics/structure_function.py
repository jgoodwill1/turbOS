"""Directional structure functions from periodic increments."""
import numpy as np
import xarray as xr
from .._core import spatial_dims, spacing, cartesian
from ..math import magnitude


def structure_function(f: xr.DataArray, lags, *, dim="x", order=2, dims=None, vector_mode="magnitude", absolute=True, skipna=False) -> xr.DataArray:
    """Periodic directional structure function at integer grid-cell lags.

    Vector increments can be measured by magnitude or longitudinal component.
    By default average over all active spatial dimensions; other dimensions
    are preserved. ell gives the physical separation magnitude along dim.
    """
    if dim not in f.dims or not np.isfinite(order) or order <= 0:
        raise ValueError("Choose a present separation dimension and positive order.")
    if vector_mode not in ("magnitude", "longitudinal") or (not absolute and order != int(order)):
        raise ValueError("Invalid vector_mode or signed noninteger order.")
    lags = np.asarray(lags)
    if lags.ndim != 1 or not lags.size or not np.issubdtype(lags.dtype, np.integer) or np.any(lags < 0) or np.any(lags > f.sizes[dim]//2):
        raise ValueError("lags must be integers from zero to half the periodic grid size.")
    dx = abs(spacing(f, dim))
    dims = spatial_dims(f) if dims is None else dims
    if "c" in f.dims:
        f = cartesian(f, "c")
        if vector_mode == "longitudinal":
            f = f.sel(c=dim, drop=True)
    results = []
    for lag in lags:
        delta = f.roll({dim: -int(lag)}, roll_coords=False) - f
        if "c" in delta.dims:
            delta = magnitude(delta)
        if absolute:
            delta = abs(delta)
        results.append((delta**order).mean(dims, skipna=skipna))
    return xr.concat(results, dim=xr.IndexVariable("ell", lags*dx)).assign_coords(lag=("ell", lags)).rename(f"S{order}")
