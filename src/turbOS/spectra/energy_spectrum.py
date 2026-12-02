"""Radial energy spectra for uniformly spaced Cartesian fields."""
import numpy as np
import xarray as xr

from .._core import cartesian, spatial_dims, spacing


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
        Remove each component's spatial mean. Defaults to True for legacy
        and False for Parseval, matching the respective original APIs.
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
    Dask requires a single chunk along each transformed dimension and c.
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
    if lengths is None:
        lengths = tuple(n * abs(spacing(f, d)) for d, n in zip(dims, shape))
    else:
        lengths = tuple(float(L) for L in lengths)
        if len(lengths) != len(dims) or any(not np.isfinite(L) or L <= 0 for L in lengths):
            raise ValueError("Provide one positive finite length per transform dimension.")
    vector = "c" in f.dims
    if vector:
        f = cartesian(f, "c")
    core = list(dims) + (["c"] if vector else [])
    axes = tuple(range(len(dims)))

    if legacy:
        if dk is not None:
            raise ValueError("Legacy mode uses its original fixed dk.")
        nx, ny = shape
        kx, ky = [np.fft.fftshift(np.fft.fftfreq(n)) * n * (2*np.pi/L)
                  for n, L in zip(shape, lengths)]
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
        dk = min(2*np.pi/L for L in lengths) if dk is None else float(dk)
        if not np.isfinite(dk) or dk <= 0:
            raise ValueError("dk must be finite and positive.")
        k_axes = [2*np.pi*np.fft.fftfreq(n, d=L/n) for n, L in zip(shape, lengths)]
        radius = np.sqrt(sum(ki**2 for ki in np.meshgrid(*k_axes, indexing="ij", sparse=True)))
        bins = np.floor(radius/dk + 0.5).astype(np.intp).ravel()
        nbins = int(bins.max()) + 1
        k = np.arange(nbins) * dk

        def shell_sum(power):
            return np.bincount(bins, weights=power.ravel(), minlength=nbins)

    def kernel(a):
        # Subtract mean explicitly in legacy mode to reproduce old arithmetic.
        if legacy and remove_mean:
            a = a - a.mean(axis=axes, keepdims=True)
        coeff = np.fft.fftn(a, axes=axes, norm="forward")
        power = 0.5 * np.abs(coeff)**2
        if vector:
            power = power.sum(axis=-1)
        if remove_mean and not legacy:
            power[(0,) * len(dims)] = 0
        result = shell_sum(power)
        return result / dk if density else result

    result = xr.apply_ufunc(
        kernel, f,
        input_core_dims=[core], output_core_dims=[["k"]],
        vectorize=True, dask="parallelized",
        dask_gufunc_kwargs={"output_sizes": {"k": len(k)}},
        output_dtypes=[np.float64],
    )
    return result.assign_coords(k=k).rename("energy_spectrum").assign_attrs(
        method=method, dk=dk, remove_mean=bool(remove_mean),
        normalization="spectral density" if density else "energy per shell",
        transform_dims=",".join(dims),
    )
