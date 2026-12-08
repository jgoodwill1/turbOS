"""Radial energy spectra for uniformly spaced Cartesian fields."""
import numpy as np
import xarray as xr

from .._core import cartesian, spatial_dims, spacing
from ..fields import squared_magnitude
from .fft import fft


def energy_spectrum(
    f: xr.DataArray,
    *,
    method="parseval",
    dims=None,
    dk=None,
    density=True,
    remove_mean=True,
    lengths=None,
) -> xr.DataArray:
    """Compute a radial energy spectrum of a scalar or Cartesian vector.

    Parameters
    ----------
    f : xr.DataArray
        Field with spatial dimensions x, y, z and optional vector dimension c.
        Other dimensions are preserved (e.g. time, or z for a 2D transform).
    method : {'parseval', 'legacy'}
        Parseval assigns every Fourier mode to exactly one shell. Legacy
        reproduces the original shifted 2D Fourier grid, strict shell bounds,
        truncated radial range and shell-width normalization.
    dims : str or sequence of str, optional
        Transform dimensions. Defaults to all active spatial axes for
        Parseval, and ('x', 'y') for legacy (only that plane is supported).
    dk : float, optional
        Parseval shell spacing; defaults to the smallest fundamental angular
        wavenumber. Legacy uses its original corner-derived spacing instead.
    density : bool
        Divide shell sums by dk. False returns energy per shell (overlapping
        shell sums in legacy mode).
    remove_mean : bool, optional
        Remove each component's spatial mean. Defaults to True. Pass False to retain the DC mode.
    lengths : sequence of float, optional
        Explicit physical domain lengths, in dims order. By default, infer
        L = N * abs(dx) from uniform grid coordinates. An override permits
        data without physical coordinates and reproduces old lenx/leny values.
    Returns
    -------
    xr.DataArray
        Spectrum with dimension k and preserved untransformed dimensions.
        For Parseval, sum(E)*dk equals mean(|f|**2)/2 when density=True;
        for density=False, sum(E) equals that energy. If remove_mean=True,
        the identity applies to fluctuations. No mass or permeability factor.
    Notes
    -----
    Assumes periodic uniform Cartesian sampling without repeated endpoints.
    Dask requires a single chunk along each transformed dimension only.
    """
    if not isinstance(f, xr.DataArray):
        raise TypeError("Expected an xarray.DataArray.")
    if method not in ("legacy", "parseval"):
        raise ValueError("method must be 'legacy' or 'parseval'.")
    if {"i", "j"} & set(f.dims):
        raise ValueError("Expected a scalar or vector field.")
    legacy = method == "legacy"
    if remove_mean is None:
        remove_mean = legacy
    if legacy and dims is None:
        dims = ("x", "y")
    dims = spatial_dims(f, dims)
    if legacy and dims != ("x", "y"):
        raise ValueError("Legacy spectrum requires dims=('x', 'y').")
    shape = tuple(f.sizes[d] for d in dims)
    if "c" in f.dims:
        f = cartesian(f, "c")
    if remove_mean and legacy:
        f = f - f.mean(dims, skipna=False)
    if lengths is not None:
        lengths = tuple(map(float, lengths))
    coeff = fft(f, dims=dims, lengths=lengths)
    kdims = [f"k_{d}" for d in dims]
    k_axes = [coeff[kd].to_numpy() for kd in kdims]
    power = 0.5 * squared_magnitude(coeff)
    axes = tuple(range(len(dims)))

    if legacy:
        if dk is not None:
            raise ValueError("Legacy mode uses its original fixed dk.")
        nx, ny = shape
        # Keep legacy arithmetic at strict shell boundaries.
        domain_lengths = (tuple(lengths) if lengths is not None else
                          tuple(n * abs(spacing(f, d)) for n, d in zip(shape, dims)))
        kx, ky = [np.fft.fftshift(np.fft.fftfreq(n)) * n * (2*np.pi/L)
                  for n, L in zip(shape, domain_lengths)]
        radius = np.sqrt(kx[:, None]**2 + ky[None, :]**2)
        dk = float(abs(radius[1, 0] - radius[0, 0]))
        k = radius[nx//2, ny//2:][:min(nx//2, ny//2)]
        order = np.argsort(radius.ravel())
        sorted_k = radius.ravel()[order]
        lower = np.searchsorted(sorted_k, k - dk, side="right")
        upper = np.searchsorted(sorted_k, k + dk, side="left")

        def shell_sum(power):
            sorted_power = np.fft.fftshift(power, axes=axes).ravel()[order]
            return np.array([sorted_power[lo:hi].sum() for lo, hi in zip(lower, upper)])
    else:
        dk = min(abs(k[1]) for k in k_axes) if dk is None else float(dk)
        if not np.isfinite(dk) or dk <= 0:
            raise ValueError("dk must be finite and positive.")
        radius = np.sqrt(sum(ki**2 for ki in np.meshgrid(*k_axes, indexing="ij", sparse=True)))
        bins = np.floor(radius/dk + 0.5).astype(np.intp).ravel()
        nbins = int(bins.max()) + 1
        k = np.arange(nbins) * dk

        def shell_sum(power):
            return np.bincount(bins, weights=power.ravel(), minlength=nbins)

    def kernel(mode_power):
        if remove_mean and not legacy:
            mode_power = mode_power.copy()
            mode_power[(0,) * len(dims)] = 0
        result = shell_sum(mode_power)
        return result / dk if density else result

    result = xr.apply_ufunc(
        kernel, power,
        input_core_dims=[kdims], output_core_dims=[["k"]],
        vectorize=True, dask="parallelized",
        dask_gufunc_kwargs={"output_sizes": {"k": len(k)}},
        output_dtypes=[np.float64],
    )
    return result.assign_coords(k=k).rename("energy_spectrum").assign_attrs(
        method=method, dk=dk, remove_mean=bool(remove_mean),
        normalization="spectral density" if density else "energy per shell",
        transform_dims=",".join(dims),
    )
