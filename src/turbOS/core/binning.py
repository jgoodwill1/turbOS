"""Radial shell geometry and weighted bin sums."""

import numpy as np
import xarray as xr

from .grid import reduction_dims


def radial_magnitude(*components):
    """Euclidean radius of broadcast-compatible Cartesian components."""
    if not components:
        raise ValueError("Provide at least one radius component.")
    radius = abs(components[0])
    for component in components[1:]:
        radius = np.hypot(radius, component)
    return radius


def radial_bin_index(radius, width):
    """Index of the nearest shell center at 0, width, 2*width, ..."""
    if not np.isfinite(width) or width <= 0:
        raise ValueError("Shell width must be positive and finite.")
    scaled = np.floor(radius / width + 0.5)
    if np.any(~np.isfinite(scaled)) or np.any(scaled < 0) or np.any(scaled >= np.iinfo(np.intp).max):
        raise ValueError("Shell indices must be finite, nonnegative integers in range.")
    return scaled.astype(np.intp)


def bin_sum(values, labels, centers, *, dims, dim="bin"):
    """Sum values by precomputed integer bin labels, retaining other dimensions.

    The label array follows the order of dims. Empty bins have zero sum.
    """
    dims = reduction_dims(values, dims)
    labels = np.asarray(labels)
    centers = np.asarray(centers)
    shape = tuple(values.sizes[d] for d in dims)
    if (
        centers.ndim != 1
        or not centers.size
        or labels.shape != shape
        or labels.dtype.kind not in "iu"
        or np.any((labels < 0) | (labels >= centers.size))
    ):
        raise ValueError("Bin labels must match the reduced grid and index the supplied centers.")
    labels = labels.astype(np.intp, copy=False).ravel()

    def sum_one(sample):
        return np.bincount(labels, weights=sample.ravel(), minlength=centers.size)

    result = xr.apply_ufunc(
        sum_one,
        values,
        input_core_dims=[list(dims)],
        output_core_dims=[[dim]],
        vectorize=True,
        dask="parallelized",
        dask_gufunc_kwargs={"output_sizes": {dim: centers.size}},
        output_dtypes=[np.float64],
    )
    return result.assign_coords({dim: centers})
