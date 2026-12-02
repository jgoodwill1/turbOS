"""Population moments and standardized moments."""
import xarray as xr
from .._core import spatial_dims


def moment(f: xr.DataArray, order: int, *, dims=None, central=True, skipna=False) -> xr.DataArray:
    """Population moment over spatial dimensions by default."""
    if not isinstance(order, int) or order < 1:
        raise ValueError("order must be a positive integer.")
    dims = spatial_dims(f) if dims is None else dims
    a = f - f.mean(dims, skipna=skipna) if central else f
    return (a**order).mean(dims, skipna=skipna).rename(f"moment_{order}")


def skewness(f: xr.DataArray, *, dims=None, skipna=False) -> xr.DataArray:
    """Standardized third central moment (population convention)."""
    var = moment(f, 2, dims=dims, skipna=skipna)
    return (moment(f, 3, dims=dims, skipna=skipna)/var.where(var > 0)**1.5).rename("skewness")


def kurtosis(f: xr.DataArray, *, dims=None, excess=False, skipna=False) -> xr.DataArray:
    """Standardized fourth central moment; Gaussian=3 (or 0 if excess)."""
    var = moment(f, 2, dims=dims, skipna=skipna)
    result = moment(f, 4, dims=dims, skipna=skipna)/var.where(var > 0)**2
    return (result - 3 if excess else result).rename("kurtosis")
