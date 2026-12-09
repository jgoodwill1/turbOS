"""Normalized periodic FFTs and their angular wavenumber coordinates."""

import numpy as np
import xarray as xr
from scipy import fft as sp_fft

from .binning import radial_magnitude
from .grid import grid_spacing, numeric_field, spatial_dims


def _forward(values, axes, *, real=False):
    transform = sp_fft.rfftn if real else sp_fft.fftn
    return transform(values, axes=axes, norm="forward")


def _inverse(values, shape, axes, *, real=False):
    transform = sp_fft.irfftn if real else sp_fft.ifftn
    return transform(values, s=shape, axes=axes, norm="forward")


def wavenumber_coords(field, dims=None, *, lengths=None, real=False):
    """Angular wavenumbers for each transformed axis in FFT order."""
    steps = grid_spacing(field, dims, lengths=lengths)
    last = next(reversed(steps))
    coords = {}
    for dim, step in steps.items():
        frequencies = sp_fft.rfftfreq if real and dim == last else sp_fft.fftfreq
        coords[f"k_{dim}"] = 2 * np.pi * frequencies(field.sizes[dim], d=step)
    return coords


def fft(field, *, dims=None, lengths=None, real=False):
    """FFT divided by the number of transformed samples, retaining batch axes.

    Wavenumber axes are named k_<dim> and use angular units. With real=True
    only the nonnegative index frequencies of the last selected axis are
    stored. The phase origin is the first grid point on each selected axis.
    """
    field = numeric_field(field, real=real)
    dims = spatial_dims(field, dims)
    coords = wavenumber_coords(field, dims, lengths=lengths, real=real)
    kdims = list(coords)
    axes = tuple(range(-len(dims), 0))
    result = xr.apply_ufunc(
        _forward,
        field,
        input_core_dims=[list(dims)],
        output_core_dims=[kdims],
        kwargs={"axes": axes, "real": real},
        dask="parallelized",
        dask_gufunc_kwargs={"output_sizes": {d: len(k) for d, k in coords.items()}},
        output_dtypes=[np.result_type(field.dtype, np.complex64)],
        keep_attrs=True,
    )
    renamed_dims = [f"k_{dim}" if dim in dims else dim for dim in field.dims]
    return result.assign_coords(coords).transpose(*renamed_dims).rename(field.name)


def ifft(coefficients, like, *, dims=None, real=False):
    """Invert a normalized FFT on the original grid of the DataArray 'like'."""
    dims = spatial_dims(like, dims)
    kdims = [f"k_{dim}" for dim in dims]
    shape = tuple(like.sizes[d] for d in dims)
    sizes = list(shape)
    if real:
        sizes[-1] = sizes[-1] // 2 + 1
    if any(coefficients.sizes.get(k) != n for k, n in zip(kdims, sizes)):
        raise ValueError("Fourier axes do not match the template grid or real transform setting.")
    if set(coefficients.dims) - set(kdims) != set(like.dims) - set(dims):
        raise ValueError("Fourier coefficients and template must have matching batch dimensions.")
    coefficients, _ = xr.align(coefficients, like, join="exact", copy=False)
    dtype = np.result_type(coefficients.dtype, np.complex64)
    if real:
        dtype = np.empty((), dtype=dtype).real.dtype
    meta = np.empty((0,) * coefficients.ndim, dtype=dtype)
    result = xr.apply_ufunc(
        _inverse,
        coefficients,
        input_core_dims=[kdims],
        output_core_dims=[list(dims)],
        kwargs={"shape": shape, "axes": tuple(range(-len(dims), 0)), "real": real},
        dask="parallelized",
        dask_gufunc_kwargs={"output_sizes": dict(zip(dims, shape)), "meta": meta},
    )
    return (
        result.transpose(*like.dims)
        .assign_coords(like.coords)
        .assign_attrs(like.attrs)
        .rename(like.name)
    )


def wavenumber_magnitude(coefficients, dims):
    """Radial angular wavenumber on selected Fourier axes."""
    dims = (dims,) if isinstance(dims, str) else tuple(dims)
    return radial_magnitude(*(coefficients.coords[f"k_{d}"] for d in dims)).rename("k_radius")


def real_fft_weights(coefficients, dim, size):
    """Multiplicity of each stored mode along the half-spectrum axis."""
    kdim = f"k_{dim}"
    weights = np.full(size // 2 + 1, 2, dtype=np.int8)
    weights[0] = 1
    if size % 2 == 0:
        weights[-1] = 1
    return xr.DataArray(weights, dims=kdim, coords={kdim: coefficients[kdim]})
