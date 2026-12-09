"""Absolute radial and directional increment moments on periodic grids."""

import numpy as np
import xarray as xr

from ..core.fourier import _forward, _inverse
from ..core.grid import cartesian, numeric_field
from ..core.increments import _periodic_difference, _sample_periodic, lag_geometry


def _fft_moment_maps(values, orders, axes, shape, vector):
    """Periodic S2 and S4 maps from correlations of field moments."""
    values = values - values.mean(axis=axes, keepdims=True)
    if not vector:
        values = values[..., None]
    squared_norm = np.einsum("...c,...c->...", values, values)
    need_second = 2 in orders
    need_fourth = 4 in orders
    if need_fourth:
        square_weight = 2 if vector else 6
        power_fourth = square_weight * abs(_forward(squared_norm, axes, real=True)) ** 2
    power_second = 0
    for i in range(values.shape[-1]):
        component = values[..., i]
        transform = _forward(component, axes, real=True)
        if need_second:
            power_second = power_second + abs(transform) ** 2
        if need_fourth:
            cubic = _forward(squared_norm * component, axes, real=True)
            power_fourth -= 8 * (transform.conj() * cubic).real
            if vector:
                for j in range(i, values.shape[-1]):
                    product = _forward(component * values[..., j], axes, real=True)
                    power_fourth += (4 if i == j else 8) * abs(product) ** 2

    def correlation(power):
        return _inverse(power, shape, axes, real=True)

    second = squared_norm.mean()
    scales = {2: second}
    maps = {2: 2 * (second - correlation(power_second))} if need_second else {}
    if need_fourth:
        fourth = np.mean(squared_norm**2)
        scales[4] = fourth
        maps[4] = 2 * fourth + correlation(power_fourth)
    return maps, scales


def _mean_valid(values, axis):
    count = np.sum(~np.isnan(values), axis=axis)
    total = np.nansum(values, axis=axis)
    result = np.full_like(total, np.nan, dtype=float)
    return np.divide(total, count, out=result, where=count != 0)


def _direct_moments(values, shifts, orders, axes, vector, skipna):
    moments = np.empty((len(orders), len(shifts)))
    for index, shift in enumerate(shifts):
        delta = _periodic_difference(values, shift, axes)
        if vector:
            square = np.einsum("...c,...c->...", delta, delta)
        else:
            square = delta**2
        for j, order in enumerate(orders):
            powered = square if order == 2 else square ** (order / 2)
            moments[j, index] = _mean_valid(powered, None) if skipna else powered.mean()
    return _mean_valid(moments, 1) if skipna else moments.mean(axis=1)


def _calculate(field, geometry, orders, method, direction, skipna):
    field = numeric_field(field, real=True)
    if {"i", "j"} & set(field.dims):
        raise ValueError("Structure function expects a scalar or vector field.")
    vector = "c" in field.dims
    if vector:
        field = cartesian(field, "c")
    if method not in ("auto", "fft", "direct"):
        raise ValueError("method must be 'auto', 'fft', or 'direct'.")
    fft_orders = set(orders) <= {2, 4}
    if method == "fft" and not fft_orders:
        raise ValueError("FFT structure functions support orders 2 and 4.")
    radial = isinstance(direction, str) and direction == "radial"
    try_fft = method == "fft" or (method == "auto" and radial and fft_orders)
    dims = geometry.dims
    axes = tuple(range(len(dims)))
    shape = tuple(field.sizes[d] for d in dims)

    def kernel(sample):
        # Double precision reduces cancellation in the even-order correlations.
        sample = sample.astype(np.result_type(sample.dtype, np.float64), copy=False)
        use_fft = try_fft and np.isfinite(sample).all()
        if method == "fft" and not use_fft:
            raise ValueError("FFT structure functions require finite data.")
        result = np.full((len(orders), len(geometry.lags)), np.nan)
        if use_fft:
            maps, scales = _fft_moment_maps(sample, orders, axes, shape, vector)
        for i, shifts in enumerate(geometry.vectors):
            if not len(shifts):
                continue
            if not use_fft:
                result[:, i] = _direct_moments(sample, shifts, orders, axes, vector, skipna)
                continue
            for j, order in enumerate(orders):
                value = _sample_periodic(maps[order], shifts).mean()
                if scales[order] == 0:
                    value = 0.0
                elif not np.isfinite(value) or value <= 1e-8 * scales[order]:
                    value = _direct_moments(sample, shifts, (order,), axes, vector, skipna)[0]
                result[j, i] = value
        return result, np.bool_(use_fft)

    core = list(dims) + (["c"] if vector else [])
    result, fft_used = xr.apply_ufunc(
        kernel,
        field,
        input_core_dims=[core],
        output_core_dims=[["order", "ell"], []],
        vectorize=True,
        dask="parallelized",
        dask_gufunc_kwargs={"output_sizes": {"order": len(orders), "ell": len(geometry.lags)}},
        output_dtypes=[np.float64, np.bool_],
    )
    coords = geometry.coords()
    coords["order"] = list(orders)
    if fft_used.ndim:
        coords["fft_used"] = fft_used
    elif fft_used.chunks is None:
        method = "fft" if fft_used.item() else "direct"
    result = result.assign_coords(coords).rename("structure_function")
    result["ell"].attrs["long_name"] = "Physical separation"
    return result.assign_attrs(
        boundary="periodic", direction=direction, method=method, transform_dims=",".join(dims)
    )


def structure_function(field, lags=None, orders=(2, 4), direction="radial", *,
                       max_lag=None, dims=None, bin_width=None, method="auto", skipna=False):
    """Compute S_p(ell) = mean(|f(x+ell) - f(x)|**p).

    lags are integer cells; max_lag generates consecutive lags starting at
    one. Set direction to a dimension name or an integer direction vector
    for directional increments. Radial shells pool shifts of similar
    physical length, keeping one representative of each opposite pair.

    The direct method supports any positive order and optional NaN
    omission per shift. FFT accelerates orders 2 and 4 on finite data.
    Auto selects FFT for finite radial S2/S4, and direct otherwise.
    """
    orders = tuple(orders)
    if not orders or any(not np.isfinite(order) or order <= 0 for order in orders):
        raise ValueError("orders must contain positive finite numbers.")
    if len(set(orders)) != len(orders):
        raise ValueError("orders must be distinct.")
    geometry = lag_geometry(
        field, lags, max_lag=max_lag, dims=dims, direction=direction, bin_width=bin_width
    )
    return _calculate(field, geometry, orders, method, direction, skipna)
