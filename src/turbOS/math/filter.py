"""Spatial coarse graining of scalar, vector and tensor fields."""
import numpy as np
import xarray as xr
from scipy.ndimage import gaussian_filter, uniform_filter
from .._core import spatial_dims, spacing, real_numeric, align_fields


def coarse_grain(f: xr.DataArray, ell: float, *, kind="boxcar", dims=None, periodic=True) -> xr.DataArray:
    """Filter spatial axes only. ell is box width or Gaussian standard deviation.

    Box widths are rounded to odd grid-cell counts (minimum one). Nonperiodic
    filtering uses reflection. Dask requires one chunk per filtered dimension.
    """
    if kind not in ("boxcar", "gaussian") or not np.isfinite(ell) or ell < 0:
        raise ValueError("Use nonnegative finite ell and kind='boxcar' or 'gaussian'.")
    if ell == 0:
        return f
    f = real_numeric(f)
    dims = spatial_dims(f, dims)
    widths = [ell / abs(spacing(f, d)) for d in dims]
    axes = tuple(range(-len(dims), 0))
    kwargs = {"axes": axes, "mode": "wrap" if periodic else "reflect"}
    if kind == "gaussian":
        func = gaussian_filter
        kwargs.update(sigma=widths)
    else:
        func = uniform_filter
        sizes = [max(1, int(round(w))) for w in widths]
        kwargs.update(size=[n if n % 2 else n + 1 for n in sizes])
    return xr.apply_ufunc(func, f, input_core_dims=[list(dims)], output_core_dims=[list(dims)], kwargs=kwargs, dask="parallelized", output_dtypes=[f.dtype], keep_attrs=True).transpose(*f.dims).rename(f.name)


def favre_filter(f: xr.DataArray, rho: xr.DataArray, ell: float, **kwargs) -> xr.DataArray:
    """Density-weighted filter: filtered(rho*f)/filtered(rho). Zero denominator -> NaN."""
    if {"c", "i", "j"} & set(rho.dims):
        raise ValueError("rho must be a scalar field.")
    f, rho = align_fields(f, rho, ("c", "i", "j"))
    den = coarse_grain(rho, ell, **kwargs)
    return (coarse_grain(rho*f, ell, **kwargs) / den.where(den != 0)).transpose(*f.dims).rename(f.name)
