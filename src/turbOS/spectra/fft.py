"""Labeled Fourier transforms."""
import numpy as np
import xarray as xr

from .._core import spatial_dims, spacing


def fft(f: xr.DataArray, *, dims=None, lengths=None) -> xr.DataArray:
    """Normalized forward FFT, referenced to the first cell of each axis.

    Uses signed uniform coordinate spacing, or positive domain lengths in
    dims order when supplied. Dask needs one chunk per transformed axis.
    """
    dims = spatial_dims(f, dims)
    if lengths is None:
        steps = [spacing(f, d) for d in dims]
    else:
        lengths = tuple(float(length) for length in lengths)
        if len(lengths) != len(dims) or any(not np.isfinite(v) or v <= 0 for v in lengths):
            raise ValueError("Provide one positive finite length per transform dimension.")
        steps = [length / f.sizes[d] for length, d in zip(lengths, dims)]
    kdims = [f"k_{d}" for d in dims]
    coords = {kd: 2*np.pi*np.fft.fftfreq(f.sizes[d], step)
              for kd, d, step in zip(kdims, dims, steps)}
    out = xr.apply_ufunc(
        np.fft.fftn, f, input_core_dims=[list(dims)], output_core_dims=[kdims],
        kwargs={"axes": tuple(range(-len(dims), 0)), "norm": "forward"},
        dask="parallelized", output_dtypes=[np.complex128],
        dask_gufunc_kwargs={"output_sizes": {kd: len(k) for kd, k in coords.items()}},
    )
    order = [f"k_{d}" if d in dims else d for d in f.dims]
    return out.assign_coords(coords).transpose(*order).rename(f.name)
