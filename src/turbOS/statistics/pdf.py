"""Probability density estimation with explicitly shared histogram bins."""
import numpy as np
import xarray as xr
from .._core import spatial_dims


def pdf(f: xr.DataArray, bins, *, dims=None) -> xr.Dataset:
    """Histogram PDF using explicit, increasing bin edges (not bin counts).

    Nonfinite samples and samples outside the supplied range are excluded.
    Normalization is conditional on samples within the range. An empty
    histogram returns NaNs. Dask requires one chunk per reduced dimension.
    """
    edges = np.asarray(bins, dtype=float)
    if edges.ndim != 1 or edges.size < 2 or not np.all(np.isfinite(edges)) or not np.all(np.diff(edges) > 0):
        raise ValueError("bins must be finite increasing bin edges.")
    dims = spatial_dims(f) if dims is None else ((dims,) if isinstance(dims, str) else tuple(dims))

    def hist(a):
        counts, _ = np.histogram(a[np.isfinite(a)], bins=edges)
        return counts

    counts = xr.apply_ufunc(hist, f, input_core_dims=[list(dims)], output_core_dims=[["bin"]], vectorize=True, dask="parallelized", dask_gufunc_kwargs={"output_sizes": {"bin": edges.size-1}}, output_dtypes=[np.int64]).assign_coords(bin=(edges[1:]+edges[:-1])/2)
    width = xr.DataArray(np.diff(edges), dims="bin", coords={"bin": counts.bin})
    total = counts.sum("bin")
    density = counts / total.where(total > 0) / width
    return xr.Dataset({"pdf": density, "count": counts, "bin_width": width}, coords={"bin_left": ("bin", edges[:-1]), "bin_right": ("bin", edges[1:])})
