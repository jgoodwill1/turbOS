"""Reusable operations on labeled scalar and vector fields."""
from operator import index

import numpy as np
import xarray as xr

from ._core import spatial_dims


def squared_magnitude(field: xr.DataArray, *, skipna=False) -> xr.DataArray:
    """Return |f|², summing the component dimension c when present."""
    wide = field.astype(np.result_type(field.dtype, np.float64), copy=False)
    power = abs(wide)**2
    return power.sum("c", skipna=skipna) if "c" in power.dims else power


def increment(field: xr.DataArray, **offsets: int) -> xr.DataArray:
    """Return f(r + offset) - f(r) for signed Cartesian offsets in cells."""
    dims = spatial_dims(field, tuple(offsets))
    shifts = {dim: -index(offsets[dim]) for dim in dims}
    wide = field.astype(np.result_type(field.dtype, np.float64), copy=False)
    return wide.roll(shifts, roll_coords=False) - wide
