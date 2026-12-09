"""Spectra of scalar and Cartesian vector fields."""

import numpy as np
import xarray as xr

from ..core.binning import bin_sum, radial_bin_index
from ..core.fourier import fft, real_fft_weights, wavenumber_magnitude
from ..core.grid import cartesian, grid_spacing, numeric_field, spatial_dims


def _field_power(field, dims, lengths, *, real, remove_mean):
    if {"i", "j"} & set(field.dims):
        raise ValueError("Spectrum expects a scalar or vector field.")
    if "c" in field.dims:
        field = cartesian(field, "c")
    if remove_mean:
        field = field - field.mean(dims, skipna=False)
    coefficients = fft(field, dims=dims, lengths=lengths, real=real)
    power = abs(coefficients) ** 2
    return power.sum("c", skipna=False) if "c" in power.dims else power


def _parseval(field, dims, lengths, dk, density, remove_mean):
    real = field.dtype.kind != "c"
    power = _field_power(field, dims, lengths, real=real, remove_mean=remove_mean)
    kdims = tuple(f"k_{d}" for d in dims)
    if dk is None:
        dk = min(abs(float(power[k][1])) for k in kdims)
    dk = float(dk)

    radius = wavenumber_magnitude(power, dims).transpose(*kdims)
    labels = radial_bin_index(radius.to_numpy(), dk)
    k = np.arange(int(labels.max()) + 1) * dk
    weights = None
    if real:
        half = dims[-1]
        weights = real_fft_weights(power, half, field.sizes[half])
        power = power * weights
    if remove_mean:
        power = power.where(radius != 0, other=0)
    spectrum = bin_sum(power, labels, k, dims=kdims, dim="k")

    if weights is not None:
        broadcast = np.broadcast_to(weights.to_numpy(), labels.shape)
        counts = np.bincount(labels.ravel(), weights=broadcast.ravel(), minlength=k.size)
        counts = counts.astype(np.int64)
    else:
        counts = np.bincount(labels.ravel(), minlength=k.size)
    spectrum = spectrum.assign_coords(mode_count=("k", counts))
    return spectrum / dk if density else spectrum, dk


def _legacy(field, dims, lengths, density, remove_mean):
    """Keep the historical shifted 2D grid and overlapping strict shell bounds."""
    steps = grid_spacing(field, dims, lengths=lengths)
    nx, ny = (field.sizes[d] for d in dims)
    lx, ly = (field.sizes[d] * abs(steps[d]) for d in dims)
    kx = np.fft.fftshift(np.fft.fftfreq(nx)) * nx * (2 * np.pi / lx)
    ky = np.fft.fftshift(np.fft.fftfreq(ny)) * ny * (2 * np.pi / ly)
    radius = np.sqrt(kx[:, None] ** 2 + ky[None, :] ** 2)
    dk = float(abs(radius[1, 0] - radius[0, 0]))
    k = radius[nx // 2, ny // 2 :][: min(nx // 2, ny // 2)]
    order = np.argsort(radius.ravel())
    sorted_radius = radius.ravel()[order]
    lower = np.searchsorted(sorted_radius, k - dk, side="right")
    upper = np.searchsorted(sorted_radius, k + dk, side="left")

    field = field.astype(np.result_type(field.dtype, np.float64), copy=False)
    power = _field_power(field, dims, lengths, real=False, remove_mean=remove_mean)

    def shell_sum(sample):
        sorted_power = np.fft.fftshift(sample).ravel()[order]
        sums = np.array([sorted_power[lo:hi].sum() for lo, hi in zip(lower, upper)])
        return sums / dk if density else sums

    spectrum = xr.apply_ufunc(
        shell_sum,
        power,
        input_core_dims=[["k_x", "k_y"]],
        output_core_dims=[["k"]],
        vectorize=True,
        dask="parallelized",
        dask_gufunc_kwargs={"output_sizes": {"k": k.size}},
        output_dtypes=[np.float64],
    )
    return spectrum.assign_coords(k=k), dk


def _spectrum(field, method, dims, dk, density, remove_mean, lengths, *, energy):
    field = numeric_field(field)
    if method not in ("parseval", "legacy"):
        raise ValueError("method must be 'parseval' or 'legacy'.")
    legacy = method == "legacy"
    if legacy and dims is None:
        dims = ("x", "y")
    dims = spatial_dims(field, dims)
    if remove_mean is None:
        remove_mean = legacy
    if legacy:
        if dims != ("x", "y") or dk is not None:
            raise ValueError("Legacy spectrum uses dims=('x', 'y') and its fixed shell width.")
        result, dk = _legacy(field, dims, lengths, density, remove_mean)
    else:
        result, dk = _parseval(field, dims, lengths, dk, density, remove_mean)

    quantity = "energy" if energy else "power"
    if energy:
        result = 0.5 * result
    result["k"].attrs["long_name"] = "Angular wavenumber magnitude"
    return result.rename(f"{quantity}_spectrum").assign_attrs(
        method=method,
        dk=dk,
        remove_mean=int(bool(remove_mean)),
        normalization="spectral density" if density else f"{quantity} per shell",
        transform_dims=",".join(dims),
    )


def energy_spectrum(field, *, method="parseval", dims=None, dk=None, density=True,
                    remove_mean=True, lengths=None):
    """Shell spectrum of half the mean square, summed over vector components.

    Integrate the Parseval spectrum with sum('k') * dk for density=True.
    Use density=False for per-shell energy. The default transforms the
    active Cartesian dimensions and removes each spatial mean. Explicit
    lengths may override N*abs(dx). Use method='legacy' for the historical
    2D overlapping shell estimator.
    """
    return _spectrum(field, method, dims, dk, density, remove_mean, lengths, energy=True)


def power_spectrum(field, *, dims=None, dk=None, density=True, remove_mean=True, lengths=None):
    """Parseval shell spectrum integrating to the mean square (no factor 1/2)."""
    return _spectrum(field, "parseval", dims, dk, density, remove_mean, lengths, energy=False)
