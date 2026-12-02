"""Finite differences on Cartesian grids."""
import numpy as np
import xarray as xr
from .._core import AXES, cartesian, spacing, zero, real_numeric


def derivative(f: xr.DataArray, dim: str, *, periodic: bool = True) -> xr.DataArray:
    """First derivative; centered second-order stencil on uniform periodic grids.

    Nonperiodic grids use xarray.differentiate. Missing dimensions raise an
    error; a present singleton dimension represents a constant direction.
    Periodic coordinates must exclude the duplicated endpoint.
    """
    if dim not in f.dims:
        raise ValueError(f"Unknown dimension {dim!r}.")
    f = real_numeric(f)
    n = f.sizes[dim]
    if n == 1:
        return zero(f)
    if n == 0 or (periodic and n < 3):
        raise ValueError("Periodic differentiation requires at least 3 points; nonperiodic at least 2.")
    dx = spacing(f, dim, uniform=periodic)
    if not periodic:
        return f.differentiate(dim, edge_order=2 if n > 2 else 1)
    return (f.roll({dim: -1}, roll_coords=False) - f.roll({dim: 1}, roll_coords=False)) / (2 * dx)


def _partial(f, dim, periodic):
    return derivative(f, dim, periodic=periodic) if dim in f.dims else zero(f)


def gradient(f: xr.DataArray, *, periodic: bool = True) -> xr.DataArray:
    """Scalar gradient (..., c) or vector gradient (..., i, j), du_i/dx_j."""
    if "c" in f.dims:
        f = cartesian(f, "c").rename(c="i")
        d = "j"
    else:
        if {"i", "j"} & set(f.dims):
            raise ValueError("gradient supports scalar and vector fields only.")
        d = "c"
    return xr.concat([_partial(f, a, periodic) for a in AXES], dim=xr.IndexVariable(d, list(AXES))).transpose(*f.dims, d)


def divergence(u: xr.DataArray, *, periodic: bool = True) -> xr.DataArray:
    """Cartesian vector divergence; absent spatial directions contribute zero."""
    u = cartesian(u, "c")
    terms = [derivative(u.sel(c=a, drop=True), a, periodic=periodic) for a in AXES if a in u.dims and u.sizes[a] > 1]
    return sum(terms[1:], terms[0]) if terms else zero(u.sel(c="x", drop=True))


def curl(u: xr.DataArray, *, periodic: bool = True) -> xr.DataArray:
    """Cartesian vector curl, including 2.5D fields."""
    u = cartesian(u, "c")
    ux, uy, uz = [u.sel(c=a, drop=True) for a in AXES]
    p = lambda f, a: _partial(f, a, periodic)
    return xr.concat([p(uz, "y") - p(uy, "z"), p(ux, "z") - p(uz, "x"), p(uy, "x") - p(ux, "y")], dim=u.c).transpose(*u.dims)


def laplacian(f: xr.DataArray, *, periodic: bool = True) -> xr.DataArray:
    """Componentwise Laplacian; compact three-point periodic second derivative."""
    f = real_numeric(f)
    terms = []
    for a in AXES:
        if a not in f.dims or f.sizes[a] == 1:
            continue
        if periodic:
            if f.sizes[a] < 3:
                raise ValueError("Periodic Laplacian requires at least 3 points.")
            dx = spacing(f, a)
            terms.append((f.roll({a: -1}, roll_coords=False) - 2*f + f.roll({a: 1}, roll_coords=False)) / dx**2)
        else:
            if f.sizes[a] < 3:
                raise ValueError("Nonperiodic Laplacian requires at least 3 points.")
            terms.append(derivative(derivative(f, a, periodic=False), a, periodic=False))
    return sum(terms[1:], terms[0]) if terms else zero(f)
