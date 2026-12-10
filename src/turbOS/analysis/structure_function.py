import numpy as np
import xarray as xr


import numpy as np
import xarray as xr


def structure_function_2d(field, lags, orders, dims=("x", "y"), *, method="direct"):
    """Average absolute increments on a periodic grid."""
    dx = float(field.dx)
    dims = (dims,) if isinstance(dims, str) else tuple(dims)
    lags = np.asarray(lags)
    lag_coord = np.arange(len(lags)) if lags.ndim == 2 else lags

    if lags.ndim == 1:
        lags = np.repeat(lags[:, None], len(dims), axis=1)
    if lags.ndim != 2 or lags.shape[1] != len(dims) or not lags.size:
        raise ValueError("Provide a nonempty lag array with one column per dimension.")
    if lags.dtype.kind not in "iu":
        raise ValueError("Lags must be integers.")
    orders = np.asarray(orders)

    if method == "direct":
        powers = xr.DataArray(orders, dims="order", coords={"order": orders})
        field = field.astype(np.result_type(field.dtype, np.float64))
        moments = []
        for lag in lags:
            shifts = dict(zip(dims, map(int, lag)))
            increment = abs(field.roll(shifts, roll_coords=False) - field)
            moments.append((increment**powers).mean(field.dims))
        result = xr.concat(moments, dim=xr.IndexVariable("lag", lag_coord))
    elif method == "fft":
        if len(dims) != 1:
            raise ValueError("method='fft' requires one dimension, such as dims='x'.")
        data = _axis_fft_moments(field, dims[0], lags[:, 0], orders)
        result = xr.DataArray(
            data, dims=("order", "lag"), coords={"order": orders, "lag": lag_coord}
        )
    else:
        raise ValueError("method must be 'direct' or 'fft'.")

    return result.transpose("order", "lag").assign_coords(
        ell=("lag", dx * np.linalg.norm(lags, axis=1)),
        **{f"lag_{dim}": ("lag", lags[:, i]) for i, dim in enumerate(dims)},
    ).rename("S")

def _axis_fft_moments(field, dim, lags, orders):
    if orders.ndim != 1 or not orders.size or not np.isin(orders, [2, 4]).all():
        raise ValueError("method='fft' supports orders 2 and 4.")
    a = np.moveaxis(field.to_numpy(), field.get_axis_num(dim), -1)
    if np.iscomplexobj(a):
        raise ValueError("method='fft' requires a real field.")
    a = a.astype(float, copy=False)
    if not a.size or not np.isfinite(a).all():
        raise ValueError("method='fft' requires a nonempty, finite field.")

    n = a.shape[-1]
    a = a.reshape(-1, n)
    _, exponent = np.frexp(np.abs(a).max())
    a = np.ldexp(a, -exponent)

    # Center each line independently because shifts stay within that line.
    u = a - a[:, :1]
    u -= u.mean(axis=-1, keepdims=True)
    u2 = u * u

    wrapped = (lags % n).astype(np.intp)
    shifts, inverse = np.unique(np.minimum(wrapped, n - wrapped), return_inverse=True)
    f1 = np.fft.rfft(u, axis=-1, norm="ortho")

    def correlation_difference(power):
        # Average over lines before the inverse FFT.
        power = power.mean(axis=0)
        power[0] = 0
        corr = np.fft.irfft(power, n=n)
        return corr[0] - corr[shifts]

    moments = {}
    if 2 in orders:
        moments[2] = 2 * correlation_difference(abs(f1) ** 2)
    if 4 in orders:
        f2 = np.fft.rfft(u2, axis=-1, norm="ortho")
        f3 = np.fft.rfft(u2 * u, axis=-1, norm="ortho")
        moments[4] = correlation_difference(
            8 * (f3 * f1.conj()).real - 6 * abs(f2) ** 2
        )

    # Recompute shifts where cancellation can affect small moments.
    small = np.zeros(shifts.size, dtype=bool)
    tolerance = np.sqrt(np.finfo(float).eps)
    for order, values in moments.items():
        reference = np.mean(u2 if order == 2 else u2 * u2)
        small |= (reference > 0) & (values <= tolerance * reference)
    for j in np.flatnonzero(small & (shifts != 0)):
        d2 = (np.roll(a, shifts[j], axis=-1) - a) ** 2
        if 2 in moments:
            moments[2][j] = d2.mean()
        if 4 in moments:
            moments[4][j] = (d2 * d2).mean()

    values = np.stack([moments[p][inverse] for p in orders])
    return np.ldexp(np.maximum(values, 0), orders.astype(int)[:, None] * exponent)

def radial_structure_function(field, lags):
    """Return S2 and S4 on a uniform, periodic 2D grid."""
    lags = np.asarray(lags)
    if lags.ndim != 1 or not lags.size or lags.dtype.kind not in "iu" or (lags < 0).any():
        raise ValueError("lags must be a nonempty 1D array of nonnegative integers")

    a = field.transpose("x", "y").to_numpy()
    if np.iscomplexobj(a):
        raise ValueError("field must contain real values")
    a = a.astype(float, copy=False)
    if not a.size or not np.isfinite(a).all():
        raise ValueError("field must be a nonempty, finite, real 2D array")

    # Scale by a power of two to keep Fourier products in range.
    _, exponent = np.frexp(np.abs(a).max())
    a = np.ldexp(a, -exponent)
    u = a - a[0, 0]
    u -= u.mean()
    u2 = u * u

    nx, ny = a.shape
    x, y = np.ogrid[:nx, :ny]
    radius = np.hypot(np.minimum(x, nx - x), np.minimum(y, ny - y))
    shells = np.floor(radius + 0.5).astype(np.intp)
    labels = shells.ravel()
    counts = np.bincount(labels)
    # The extra bin represents lags beyond the grid's maximum.
    lookup = np.minimum(lags, counts.size).astype(np.intp)

    def radial_difference(power):
        power[0, 0] = 0  # This term cancels in C(0) - C(r).
        corr = np.fft.irfft2(power, s=a.shape, axes=(0, 1))
        sums = np.bincount(labels, weights=(corr[0, 0] - corr).ravel())
        means = np.full(counts.size + 1, np.nan)
        np.divide(sums, counts, out=means[:-1], where=counts > 0)
        return means

    f1 = np.fft.rfft2(u, norm="ortho")
    s2 = 2 * radial_difference(abs(f1) ** 2)
    f2 = np.fft.rfft2(u2, norm="ortho")
    f3 = np.fft.rfft2(u2 * u, norm="ortho")
    # The real cross-spectrum averages C_31(r) and C_31(-r).
    s4 = radial_difference(8 * (f3 * f1.conj()).real - 6 * abs(f2) ** 2)

    # Recompute small fourth moments directly when cancellation can matter.
    m4 = np.mean(u2 * u2)
    if m4 > 0:
        small = (lookup != 0) & (s4[lookup] <= np.sqrt(np.finfo(float).eps) * m4)
        for lag in np.unique(lookup[small]):
            sum2 = sum4 = 0.0
            for i, j in np.argwhere(shells == lag):
                opposite = ((-i) % nx, (-j) % ny)
                if (i, j) > opposite:
                    continue
                weight = 1 if (i, j) == opposite else 2
                d = np.roll(a, (i, j), axis=(0, 1)) - a
                d2 = d * d
                sum2 += weight * d2.mean()
                sum4 += weight * (d2 * d2).mean()
            s2[lag] = sum2 / counts[lag]
            s4[lag] = sum4 / counts[lag]

    moments = np.maximum(np.stack((s2[lookup], s4[lookup])), 0)
    orders = np.array([2, 4])
    return xr.DataArray(
        np.ldexp(moments, orders[:, None] * exponent),
        dims=("order", "lag"),
        coords={"order": orders, "lag": lags, "ell": ("lag", lags * float(field.dx))},
        name="S",
    )

def scale_kurtosis(field, lags, dims = 'radial'):
    if dims == 'radial':
        sf = radial_structure_function(field, lags)
        k = sf.sel(order=4) / sf.sel(order=2)**2
    elif dims == ('x' or 'y'):
        sf = structure_function_2d(field, lags, [2,4], dims="x")
        k = sf.sel(order=4) / sf.sel(order=2)**2
    return k