"""Named-axis boxcar, Gaussian, Fourier, and Favre filters."""

import numpy as np
import xarray as xr
from scipy.ndimage import gaussian_filter, uniform_filter

from .fourier import fft, ifft, wavenumber_magnitude
from .grid import COMPONENT_DIMS, align_fields, grid_spacing, numeric_field, require_field, spatial_dims


def kfilter(field, kcut, *, dims=None, lengths=None):
    """Isotropic sharp low-pass filter retaining angular wavenumbers |k| <= kcut."""
    field = numeric_field(field)
    if not np.isfinite(kcut) or kcut < 0:
        raise ValueError("kcut must be nonnegative and finite.")
    dims = spatial_dims(field, dims)
    real = field.dtype.kind != "c"
    coefficients = fft(field, dims=dims, real=real, lengths=lengths)
    mask = wavenumber_magnitude(coefficients, dims) <= kcut
    return ifft(coefficients.where(mask, other=0), field, dims=dims, real=real).assign_attrs(
        kfilter_cutoff=float(kcut)
    )


def coarse_grain(field, ell, *, kind="boxcar", dims=None, periodic=True):
    """Spatial filter with ell in coordinate units.

    ell is box width, Gaussian standard deviation, or 2*pi/kcut for the
    sharp spectral filter. Box widths round to odd cell counts. Gaussian
    and boxcar boundary modes are wrap for periodic and reflect otherwise.
    """
    require_field(field)
    if kind not in ("boxcar", "gaussian", "spectral") or not np.isfinite(ell) or ell < 0:
        raise ValueError("Use nonnegative finite ell and kind='boxcar', 'gaussian', or 'spectral'.")
    if kind == "spectral" and not periodic:
        raise ValueError("The spectral filter requires periodic boundaries.")
    if ell == 0:
        return field
    if kind == "spectral":
        return kfilter(field, 2 * np.pi / ell, dims=dims)

    field = numeric_field(field)
    steps = grid_spacing(field, dims)
    dims = list(steps)
    widths = [ell / abs(step) for step in steps.values()]
    kwargs = {
        "axes": tuple(range(-len(dims), 0)),
        "mode": "wrap" if periodic else "reflect",
    }
    if kind == "gaussian":
        filter_kernel = gaussian_filter
        kwargs["sigma"] = widths
    else:
        filter_kernel = uniform_filter
        cells = [max(1, round(width)) for width in widths]
        kwargs["size"] = [n + (n % 2 == 0) for n in cells]

    return xr.apply_ufunc(
        filter_kernel,
        field,
        input_core_dims=[dims],
        output_core_dims=[dims],
        kwargs=kwargs,
        dask="parallelized",
        output_dtypes=[field.dtype],
        keep_attrs=True,
    ).transpose(*field.dims).rename(field.name)


def favre_filter(field, rho, ell, **kwargs):
    """Density-weighted filter overline(rho*field)/overline(rho)."""
    rho = numeric_field(rho, real=True)
    if set(COMPONENT_DIMS) & set(rho.dims):
        raise ValueError("rho must be a scalar field.")
    field, rho = align_fields(numeric_field(field), rho, COMPONENT_DIMS)
    numerator = coarse_grain(rho * field, ell, **kwargs)
    denominator = coarse_grain(rho, ell, **kwargs)
    return (
        (numerator / denominator.where(denominator != 0))
        .transpose(*field.dims)
        .rename(field.name)
        .assign_attrs(field.attrs)
    )
