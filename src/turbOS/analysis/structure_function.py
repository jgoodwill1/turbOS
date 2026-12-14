"""Spatial moments of absolute increments on periodic grids.

Use structure_function_2d for specific displacement vectors and
radial_structure_function for averages over displacement shells.
"""

import numpy as np
import xarray as xr


_CANCELLATION_TOLERANCE = np.sqrt(np.finfo(float).eps)


def structure_function_2d(field, lags, orders, dims=("x", "y"), *, method="direct"):
    """Return S(order, lag) = mean(|field shifted by lag - field|**order).

    Lags are integer grid shifts. A 1D array applies each shift to every
    dimension in dims. For example, lag 3 with dims=("x", "y") gives the
    diagonal shift (3, 3). A 2D array gives one displacement per row, with
    columns in the order of dims. Use dims="x" or dims="y" for axis lags.

    The mean is over all field dimensions. The direct method uses periodic
    rolls. The FFT method requires one shift dimension, a finite real field,
    and orders 2 or 4.

    The result gives individual shifts in lag_<dim> and their Euclidean
    lengths in ell, using field.dx as the spacing along each axis.
    """
    dx = float(field.dx)
    dims = (dims,) if isinstance(dims, str) else tuple(dims)
    lags = np.asarray(lags)

    if lags.ndim == 1:
        lag_coord = lags
        lags = np.repeat(lags[:, None], len(dims), axis=1)
    elif lags.ndim == 2:
        lag_coord = np.arange(len(lags))
    if lags.ndim != 2 or lags.shape[1] != len(dims) or not lags.size:
        raise ValueError("Provide a nonempty lag array with one column per dimension.")
    if lags.dtype.kind not in "iu":
        raise ValueError("Lags must be integers.")
    orders = np.asarray(orders)

    if method == "direct":
        field = field.astype(np.result_type(field.dtype, np.float64))
        powers = xr.DataArray(orders, dims="order", coords={"order": orders})
        moments = []
        for displacement in lags:
            shifts = dict(zip(dims, map(int, displacement)))
            increment = abs(field.roll(shifts, roll_coords=False) - field)
            moments.append((increment**powers).mean(field.dims))
        result = xr.concat(moments, dim=xr.IndexVariable("lag", lag_coord))
    elif method == "fft":
        if len(dims) != 1:
            raise ValueError("method='fft' requires one dimension, such as dims='x'.")
        moments = _directional_fft_moments(field, dims[0], lags[:, 0], orders)
        result = xr.DataArray(
            moments, dims=("order", "lag"), coords={"order": orders, "lag": lag_coord}
        )
    else:
        raise ValueError("method must be 'direct' or 'fft'.")

    return result.transpose("order", "lag").assign_coords(
        ell=("lag", dx * np.linalg.norm(lags, axis=1)),
        **{f"lag_{dim}": ("lag", lags[:, i]) for i, dim in enumerate(dims)},
    ).rename("S")


def radial_structure_function(field, lags):
    """Return S(order, lag) for orders 2 and 4 on a periodic x-y grid.

    Each nonnegative integer lag selects a shell of displacement vectors
    whose shortest periodic lengths round to that lag in grid cells.
    Each vector in the shell has equal weight. Empty shells return NaN.
    The finite real field must have equal x and y spacing, given by field.dx.
    """
    lags = np.asarray(lags)
    if lags.ndim != 1 or not lags.size or lags.dtype.kind not in "iu" or (lags < 0).any():
        raise ValueError("lags must be a nonempty 1D array of nonnegative integers")

    values, exponent = _scale_fft_field(field.transpose("x", "y").to_numpy())
    orders = np.array([2, 4])

    nx, ny = values.shape
    x, y = np.ogrid[:nx, :ny]
    radius = np.hypot(np.minimum(x, nx - x), np.minimum(y, ny - y))
    shells = np.floor(radius + 0.5).astype(np.intp)
    labels = shells.ravel()
    counts = np.bincount(labels)

    # Reserve one NaN bin for requests beyond the largest available shell.
    lookup = np.minimum(lags, counts.size).astype(np.intp)
    shell_means = {}
    for order, moment_map, reference in _fft_increment_moments(values, orders, axes=(0, 1)):
        sums = np.bincount(labels, weights=moment_map.ravel())
        del moment_map  # Release this displacement map before computing the next order.
        means = np.full(counts.size + 1, np.nan)
        np.divide(sums, counts, out=means[:-1], where=counts > 0)
        shell_means[order] = means
        if order == 4:
            fourth_moment_reference = reference

    # Very small S4 can lose precision in the FFT subtraction.
    if fourth_moment_reference > 0:
        small = (
            shell_means[4][lookup] <= _CANCELLATION_TOLERANCE * fourth_moment_reference
        )
        for lag in np.unique(lookup[small & (lookup != 0)]):
            sum2 = sum4 = 0.0
            for i, j in np.argwhere(shells == lag):
                # Opposite shifts have identical even moments. Count both once.
                opposite = ((-i) % nx, (-j) % ny)
                if (i, j) > opposite:
                    continue
                weight = 1 if (i, j) == opposite else 2
                squared_increment = (np.roll(values, (i, j), axis=(0, 1)) - values) ** 2
                sum2 += weight * squared_increment.mean()
                sum4 += weight * (squared_increment**2).mean()
            shell_means[2][lag] = sum2 / counts[lag]
            shell_means[4][lag] = sum4 / counts[lag]

    return xr.DataArray(
        _restore_moments(shell_means, orders, lookup, exponent),
        dims=("order", "lag"),
        coords={"order": orders, "lag": lags, "ell": ("lag", lags * float(field.dx))},
        name="S",
    )


def scale_kurtosis(field, lags, dims="radial"):
    """Return S4 / S2**2 for radial shells or shifts along x or y.

    Kurtosis is undefined where S2 is zero, including at zero lag.
    """
    if dims == "radial":
        moments = radial_structure_function(field, lags)
    elif dims in ("x", "y"):
        moments = structure_function_2d(field, lags, [2, 4], dims=dims)
    else:
        raise ValueError("dims must be 'radial', 'x', or 'y'.")
    return moments.sel(order=4) / moments.sel(order=2) ** 2


def _directional_fft_moments(field, dim, lags, orders):
    """Average FFT correlations over the periodic lines parallel to dim."""
    if orders.ndim != 1 or not orders.size or not np.isin(orders, [2, 4]).all():
        raise ValueError("method='fft' supports orders 2 and 4.")

    lines = np.moveaxis(field.to_numpy(), field.get_axis_num(dim), -1)
    values, exponent = _scale_fft_field(lines)
    n = values.shape[-1]
    values = values.reshape(-1, n)

    # Wrap and fold opposite shifts before selecting even moments.
    wrapped = (lags % n).astype(np.intp)
    shifts, inverse = np.unique(np.minimum(wrapped, n - wrapped), return_inverse=True)
    moments = {}
    small = np.zeros(shifts.size, dtype=bool)
    for order, moment_map, reference in _fft_increment_moments(values, orders, axes=(1,)):
        estimates = moment_map[shifts]
        moments[order] = estimates
        small |= (reference > 0) & (estimates <= _CANCELLATION_TOLERANCE * reference)

    # Recompute shifts where the correlation subtraction can lose precision.
    for index in np.flatnonzero(small & (shifts != 0)):
        squared_increment = (np.roll(values, shifts[index], axis=-1) - values) ** 2
        if 2 in moments:
            moments[2][index] = squared_increment.mean()
        if 4 in moments:
            moments[4][index] = (squared_increment**2).mean()

    return _restore_moments(moments, orders, inverse, exponent)


def _scale_fft_field(values):
    """Scale by a power of two to keep Fourier products in range."""
    if np.iscomplexobj(values):
        raise ValueError("FFT structure functions require a real field.")
    values = values.astype(float, copy=False)
    if not values.size or not np.isfinite(values).all():
        raise ValueError("FFT structure functions require a nonempty, finite field.")
    _, exponent = np.frexp(np.abs(values).max())
    return np.ldexp(values, -exponent), exponent


def _fft_increment_moments(values, orders, axes):
    """Yield each order, its displacement map, and its cancellation reference.

    The input is either a 2D grid or a stack of 1D lines. In the latter
    case, average the spectra over lines before the inverse FFT.
    """
    directional = len(axes) == 1
    origin = values[:, :1] if directional else values[0, 0]
    centered = values - origin
    centered -= centered.mean(axis=axes, keepdims=True)
    squared = centered**2
    shape = tuple(values.shape[axis] for axis in axes)
    f1 = np.fft.rfftn(centered, axes=axes, norm="ortho")

    def correlation_difference(spectrum):
        if directional:
            spectrum = spectrum.mean(axis=0)
        spectrum.flat[0] = 0  # The zero-frequency term cancels in C(0) - C(lag).
        inverse_axes = tuple(range(spectrum.ndim))
        correlation = np.fft.irfftn(spectrum, s=shape, axes=inverse_axes)
        return np.subtract(correlation.flat[0], correlation, out=correlation)

    if 2 in orders:
        # S2(lag) = 2 * [C11(0) - C11(lag)].
        second_moment = correlation_difference(2 * abs(f1) ** 2)
        yield 2, second_moment, squared.mean()
        del second_moment
    if 4 in orders:
        f2 = np.fft.rfftn(squared, axes=axes, norm="ortho")
        f3 = np.fft.rfftn(squared * centered, axes=axes, norm="ortho")
        # Expanding the fourth power gives 8 * delta C31 - 6 * delta C22.
        # The real cross-spectrum averages C31(lag) and C31(-lag).
        fourth_moment = correlation_difference(8 * (f3 * f1.conj()).real - 6 * abs(f2) ** 2)
        yield 4, fourth_moment, (squared**2).mean()


def _restore_moments(moments, orders, indices, exponent):
    """Select the requested moments and undo the power-of-two scaling."""
    values = np.stack([moments[order][indices] for order in orders])
    return np.ldexp(np.maximum(values, 0), orders.astype(int)[:, None] * exponent)
