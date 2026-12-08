"""Radial and directional structure functions on periodic, uniform 2D grids."""
import numpy as np
import xarray as xr


def _vectors(lags, dx, dy):
    # Generate only requested shells. Keep one vector from each +/- pair.
    # Use hypot for the final shell test to preserve the direct estimator.
    for lag in lags:
        lo, hi = (lag - 0.5)*dx, (lag + 0.5)*dx
        ix = np.arange(lag + 1)
        x = ix*dx
        ymin = np.maximum(0, np.floor(np.sqrt(np.maximum(lo**2 - x*x, 0))/dy).astype(int) - 1)
        ymax = np.ceil(np.sqrt(np.maximum(hi**2 - x*x, 0))/dy).astype(int) + 1
        counts = ymax - ymin + 1
        a = np.repeat(ix, counts)
        b = np.repeat(ymin, counts) + np.arange(counts.sum()) - np.repeat(np.cumsum(counts)-counts, counts)
        a, b = np.concatenate((a, a[b > 0])), np.concatenate((b, -b[b > 0]))
        keep = ((a > 0) | (b > 0)) & (np.floor(np.hypot(a*dx, b*dy)/dx + 0.5) == lag)
        yield a[keep], b[keep]


def _fft_maps(f, orders):
    """Circular correlations of scalar or vector increments (orders 2, 4)."""
    f = f - f.mean(axis=(0, 1), keepdims=True)
    if f.ndim == 2:
        f = f[..., None]
    shape = f.shape[:2]
    n = shape[0]*shape[1]
    A = np.einsum('xyc,xyc->xy', f, f)
    P2 = np.zeros((shape[0], shape[1]//2 + 1))
    need4 = 4 in orders
    if need4:
        P4 = (6 if f.shape[-1] == 1 else 2)*np.abs(np.fft.rfft2(A))**2
    for i in range(f.shape[-1]):
        Fi = np.fft.rfft2(f[..., i])
        P2 += np.abs(Fi)**2
        if need4:
            P4 -= 8*np.real(Fi.conj()*np.fft.rfft2(A*f[..., i]))
            for j in range(i, f.shape[-1]) if f.shape[-1] > 1 else ():
                Fij = np.fft.rfft2(f[..., i]*f[..., j])
                P4 += (4 if i == j else 8)*np.abs(Fij)**2
    def corr(P):
        return np.fft.irfft2(P, s=shape, axes=(0, 1))/n
    scales = {2: A.mean()}
    maps = {2: 2*(scales[2] - corr(P2))} if 2 in orders else {}
    if need4:
        scales[4] = np.mean(A*A)
        maps[4] = 2*scales[4] + corr(P4)
    return maps, scales


def radial_structure_function(field, lags, orders=(2, 4), method='auto',
                              direction='radial'):
    """Absolute radial or directional increment moments with periodic boundaries.

    field: DataArray with x, y and optionally c (vector magnitude).
    lags: positive integer cell separations; shells centered at lags*dx,
          with width dx for radial calculations. For x or y, lags are
          exact integer shifts along that axis.
    direction: radial, x, or y.
    method: auto (FFT for finite radial S2/S4, direct otherwise), fft, or direct.
    NaNs propagate. Very small FFT moments are recomputed in direct space.
    Returns a DataArray indexed by order and physical separation ell.
    """
    lags = np.asarray(lags)
    if (lags.ndim != 1 or not lags.size or not np.all(np.isfinite(lags))
            or np.any(lags < 1) or np.any(lags != np.floor(lags))):
        raise ValueError('lags must be a nonempty array of positive integer cells')
    lags = lags.astype(int)
    orders = tuple(orders)
    if not orders or any(not np.isfinite(p) or p <= 0 for p in orders):
        raise ValueError('orders must be positive finite numbers')
    if method not in ('auto', 'fft', 'direct'):
        raise ValueError('method must be auto, fft, or direct')
    if direction not in ('radial', 'x', 'y'):
        raise ValueError("direction must be 'radial', 'x', or 'y'")
    dims = ('x', 'y', 'c') if 'c' in field.dims else ('x', 'y')
    if set(field.dims) != set(dims):
        raise ValueError('field must have x, y and optionally c dimensions')
    spacing = []
    for d in ('x', 'y'):
        steps = np.diff(field[d].values)
        if not steps.size or steps[0] <= 0 or not np.allclose(steps, steps[0], atol=0):
            raise ValueError('coordinates must be uniform and increasing')
        spacing.append(float(steps[0]))
    dx, dy = spacing
    f = np.asarray(field.transpose(*dims).values, dtype=np.float64)
    nx, ny = f.shape[:2]
    fft_ok = set(orders) <= {2, 4} and np.isfinite(f).all()
    if method == 'fft' and not fft_ok:
        raise ValueError('FFT requires finite data and orders 2 and/or 4')
    use_fft = fft_ok and (method == 'fft' or
                          (method == 'auto' and direction == 'radial'))
    maps, scales = _fft_maps(f, orders) if use_fft else ({}, {})
    # Allocate padded field and increment buffer only if direct work is needed.
    wrapped = delta = None
    # For directional calculations only pad the required axis; reduce
    # shifts modulo the domain size to avoid unnecessary padding.
    if direction == 'radial':
        mx = int(lags.max())
        my = int(np.floor((mx + 0.5)*dx/dy))
        yleft = my
        vectors = _vectors(lags, dx, dy)
    elif direction == 'x':
        mx, my, yleft = int((lags % nx).max()), 0, 0
        vectors = ((np.array([lag % nx]), np.array([0])) for lag in lags)
    else:
        mx, my, yleft = 0, int((lags % ny).max()), 0
        vectors = ((np.array([0]), np.array([lag % ny])) for lag in lags)
    ells = lags * (dy if direction == 'y' else dx)
    def direct(a, b, powers):
        nonlocal wrapped, delta
        if wrapped is None:
            wrapped = np.pad(f, ((0, mx), (yleft, my)) + ((0, 0),)*(f.ndim-2), mode='wrap')
            delta = np.empty_like(f)
        moments = np.zeros(len(powers))
        for i, j in zip(a, b):
            np.subtract(wrapped[i:i+nx, yleft+j:yleft+j+ny], f, out=delta)
            np.square(delta, out=delta)
            q = delta.sum(axis=-1) if f.ndim == 3 else delta
            for k, p in enumerate(powers):
                moments[k] += np.mean(q if p == 2 else q*q if p == 4 else q**(p/2))
        return moments/len(a)
    sf = np.full((len(orders), len(lags)), np.nan)
    counts = np.zeros(len(lags), dtype=int)
    for i, (a, b) in enumerate(vectors):
        counts[i] = len(a)
        if not len(a):
            continue
        if not use_fft:
            sf[:, i] = direct(a, b, orders)
            continue
        for j, p in enumerate(orders):
            value = maps[p][a % nx, b % ny].mean()
            if scales[p] == 0:
                value = 0.0
            elif not np.isfinite(value) or value <= 1e-8*scales[p]:
                value = direct(a, b, (p,))[0]
            sf[j, i] = value
    return xr.DataArray(sf, dims=('order', 'ell'),
                        coords={'order': list(orders), 'ell': ells,
                                'lag_cells': ('ell', lags), 'lag_nx': ('ell', lags/nx),
                                'n_vectors': ('ell', counts)},
                        name='structure_function',
                        attrs={'boundary': 'periodic', 'direction': direction,
                               'method': 'fft' if use_fft else 'direct'})


def radial_kurtosis(field, lags, method='auto', direction='radial'):
    sf = radial_structure_function(field, lags, orders=(2, 4), method=method,
                                   direction=direction)
    s2, s4 = (sf.sel(order=p, drop=True) for p in (2, 4))
    return (s4 / s2.where(s2 > 0)**2).rename('kurtosis')


def structure_function_kurtosis(field, lags, method='auto', direction='radial'):
    """Return S2, S4 and K in a single Dataset without repeating increments."""
    sf = radial_structure_function(field, lags, orders=(2, 4), method=method,
                                   direction=direction)
    s2, s4 = (sf.sel(order=p, drop=True) for p in (2, 4))
    return xr.Dataset({'S2': s2, 'S4': s4, 'K': s4 / s2.where(s2 > 0)**2}, attrs=sf.attrs)
