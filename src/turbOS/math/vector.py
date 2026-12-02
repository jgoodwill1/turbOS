"""Cartesian vector algebra."""
import numpy as np
import xarray as xr
from .._core import cartesian, align_fields


def dot(a: xr.DataArray, b: xr.DataArray) -> xr.DataArray:
    """Vector dot product (bilinear, not a complex Hermitian product)."""
    a, b = align_fields(cartesian(a, "c"), cartesian(b, "c"), ("c",), ("c",))
    return xr.dot(a, b, dim="c")


def cross(a: xr.DataArray, b: xr.DataArray) -> xr.DataArray:
    """Cartesian vector cross product."""
    a, b = align_fields(cartesian(a, "c"), cartesian(b, "c"), ("c",), ("c",))
    return xr.cross(a, b, dim="c").transpose(*a.dims)


def magnitude(a: xr.DataArray) -> xr.DataArray:
    """Euclidean vector magnitude."""
    a = cartesian(a, "c")
    return np.sqrt((abs(a)**2).sum("c", skipna=False))


def normalize(a: xr.DataArray) -> xr.DataArray:
    """Unit vector; zero magnitude is represented by NaN."""
    a = cartesian(a, "c")
    m = magnitude(a)
    return a / m.where(m != 0)
