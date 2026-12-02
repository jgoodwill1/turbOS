"""Labeled Fourier transforms."""
import numpy as np
import xarray as xr
from .._core import spatial_dims, spacing


def fft(f: xr.DataArray, *, dims=None) -> xr.DataArray:
    """Forward FFT normalized by grid size; angular wavenumbers in k_x etc.

    Periodic uniform grid, with phase referenced to first grid point.
    Dask requires one chunk per transformed dimension.
    """
    dims = spatial_dims(f, dims)
    kdims = [f"k_{d}" for d in dims]
    k = {kd: 2*np.pi*np.fft.fftfreq(f.sizes[d], d=spacing(f, d)) for d, kd in zip(dims, kdims)}
    out = xr.apply_ufunc(np.fft.fftn, f, input_core_dims=[list(dims)], output_core_dims=[kdims], kwargs={"axes": tuple(range(-len(dims), 0)), "norm": "forward"}, dask="parallelized", dask_gufunc_kwargs={"output_sizes": {kd: f.sizes[d] for d, kd in zip(dims, kdims)}}, output_dtypes=[np.complex128])
    return out.assign_coords(k).transpose(*(f"k_{d}" if d in dims else d for d in f.dims)).rename(f.name)
