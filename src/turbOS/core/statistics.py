"""Named-axis reductions, population moments, and snapshot averaging."""

from numbers import Integral

import numpy as np
import xarray as xr

from .grid import numeric_field, reduction_dims


def mean(field, *, dims=None, skipna=False):
    """Average over selected dimensions, retaining metadata and other axes."""
    return field.mean(reduction_dims(field, dims), skipna=skipna, keep_attrs=True)


def standardize(field, *, dims=None, skipna=False):
    """Subtract the population mean and divide by standard deviation."""
    field = numeric_field(field, real=True)
    dims = reduction_dims(field, dims)
    fluctuation = field - mean(field, dims=dims, skipna=skipna)
    sigma = field.std(dims, skipna=skipna)
    return (fluctuation / sigma.where(sigma > 0)).rename(field.name)


def moment(field, order, *, dims=None, central=True, skipna=False):
    """Population moment about the mean, or about zero with central=False."""
    if not isinstance(order, Integral) or order < 1:
        raise ValueError("order must be a positive integer.")
    field = numeric_field(field, real=True)
    dims = reduction_dims(field, dims)
    if central:
        field = field - mean(field, dims=dims, skipna=skipna)
    return (field**order).mean(dims, skipna=skipna).rename(f"moment_{order}")


def ratio_to_variance(numerator, variance, exponent=2):
    """Normalize a moment by a positive power of variance."""
    return numerator / variance.where(variance > 0)**exponent


def skewness(field, *, dims=None, skipna=False):
    """Population skewness."""
    variance = moment(field, 2, dims=dims, skipna=skipna)
    third = moment(field, 3, dims=dims, skipna=skipna)
    return ratio_to_variance(third, variance, 1.5).rename("skewness")


def kurtosis(field, *, dims=None, excess=False, skipna=False):
    """Population kurtosis, or excess kurtosis if requested."""
    variance = moment(field, 2, dims=dims, skipna=skipna)
    fourth = moment(field, 4, dims=dims, skipna=skipna)
    result = ratio_to_variance(fourth, variance)
    return (result - 3 if excess else result).rename("kurtosis")


def pdf(field, bins, *, dims=None):
    """Histogram PDF conditional on finite samples within the supplied edges."""
    field = numeric_field(field, real=True)
    edges = np.asarray(bins, dtype=float)
    if (
        edges.ndim != 1
        or edges.size < 2
        or not np.isfinite(edges).all()
        or not np.all(np.diff(edges) > 0)
    ):
        raise ValueError("bins must be finite increasing bin edges.")
    dims = reduction_dims(field, dims)

    def histogram(sample):
        return np.histogram(sample[np.isfinite(sample)], bins=edges)[0]

    centers = (edges[1:] + edges[:-1]) / 2
    counts = xr.apply_ufunc(
        histogram,
        field,
        input_core_dims=[list(dims)],
        output_core_dims=[["bin"]],
        vectorize=True,
        dask="parallelized",
        dask_gufunc_kwargs={"output_sizes": {"bin": centers.size}},
        output_dtypes=[np.int64],
    ).assign_coords(bin=centers)
    width = xr.DataArray(np.diff(edges), dims="bin", coords={"bin": centers})
    total = counts.sum("bin")
    density = counts / total.where(total > 0) / width
    return xr.Dataset(
        {"pdf": density, "count": counts, "bin_width": width},
        coords={"bin_left": ("bin", edges[:-1]), "bin_right": ("bin", edges[1:])},
    )


def time_average(run, slices, variables, transform=None):
    """Average snapshots one at a time through run.load_xarray."""
    total = None
    for count, index in enumerate(slices, start=1):
        snapshot = run.load_xarray(index, variables=variables)
        if transform is not None:
            snapshot = transform(snapshot)
        if not isinstance(snapshot, xr.Dataset):
            raise TypeError("Snapshot transforms must return an xarray.Dataset.")

        if total is None:
            total = snapshot.map(numeric_field, keep_attrs=True)
            attrs = snapshot.attrs.copy()
            variable_attrs = {name: snapshot[name].attrs.copy() for name in snapshot}
        else:
            if set(total) != set(snapshot) or any(
                set(total[name].dims) != set(snapshot[name].dims) for name in total
            ):
                raise ValueError("Snapshots must have matching variables and dimensions.")
            with xr.set_options(arithmetic_join="exact"):
                total = total + snapshot
    if total is None:
        raise ValueError("slices cannot be empty.")

    result = total / count
    for name, data_attrs in variable_attrs.items():
        result[name].attrs = data_attrs
    result.attrs = {k: v for k, v in attrs.items() if k not in ("time", "snapshot")}
    result.attrs["n_averaged"] = count
    return result
