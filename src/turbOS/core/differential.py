"""Finite differences on collocated Cartesian grids."""

import xarray as xr

from .grid import AXES, cartesian, numeric_field, spacing
from .tensor import symmetric
from .vector import create_vector


def derivative(field, dim, *, periodic=True, order=None):
    """First derivative along a named dimension.

    Set order=2 or order=4 to require that accuracy. Fourth order requires
    a uniform periodic grid with at least five points. Second order needs
    three points. With order=None, periodic grids use the highest available
    order and nonperiodic grids use xarray.differentiate with second-order
    edges (first-order edges for two points).
    A singleton axis has zero derivative.
    """
    if order not in (None, 2, 4):
        raise ValueError("Derivative order must be None, 2, or 4.")
    if order == 4 and not periodic:
        raise ValueError("Fourth-order differentiation requires a periodic grid.")
    field = numeric_field(field, real=True)
    if dim not in field.dims:
        raise ValueError(f"Unknown dimension {dim!r}.")
    size = field.sizes[dim]
    if size == 1:
        return xr.zeros_like(field)
    if order == 4 and size < 5:
        raise ValueError(f"Fourth-order differentiation requires at least five points along {dim!r}.")
    if order == 2 and size < 3:
        raise ValueError(f"Second-order differentiation requires at least three points along {dim!r}.")
    if size < (3 if periodic else 2):
        raise ValueError("Differentiation needs at least 3 periodic or 2 nonperiodic points.")
    dx = spacing(field, dim, uniform=periodic)
    if not periodic:
        return field.differentiate(dim, edge_order=2 if size > 2 else 1)
    ahead = field.roll({dim: -1}, roll_coords=False)
    behind = field.roll({dim: 1}, roll_coords=False)
    nearest = ahead - behind
    if order == 2 or size < 5:
        return nearest / (2 * dx)
    far_ahead = field.roll({dim: -2}, roll_coords=False)
    far_behind = field.roll({dim: 2}, roll_coords=False)
    return (8 * nearest - (far_ahead - far_behind)) / (12 * dx)

def _partial(field, dim, periodic):
    if dim in field.dims:
        return derivative(field, dim, periodic=periodic)
    return xr.zeros_like(field)


def gradient(field, *, periodic=True):
    """Scalar gradient (c) or vector gradient (i, j), with G_ij = d u_i/d x_j."""
    field = numeric_field(field, real=True)
    if {"i", "j"} & set(field.dims):
        raise ValueError("gradient accepts scalar and vector fields.")
    dim = "c"
    if "c" in field.dims:
        field = cartesian(field, "c").rename(c="i")
        dim = "j"
    parts = [_partial(field, axis, periodic) for axis in AXES]
    return xr.concat(parts, dim=xr.IndexVariable(dim, list(AXES))).transpose(*field.dims, dim)


def divergence(u, *, periodic=True):
    """Cartesian divergence with zero derivatives along absent directions."""
    u = numeric_field(cartesian(u, "c"), real=True)
    return sum(_partial(u.sel(c=axis, drop=True), axis, periodic) for axis in AXES)


def curl(u, *, periodic=True):
    """Cartesian curl for 1D, 2D, or 3D Cartesian vector fields."""
    u = numeric_field(cartesian(u, "c"), real=True)
    ux, uy, uz = [u.sel(c=axis, drop=True) for axis in AXES]
    return create_vector(
        _partial(uz, "y", periodic) - _partial(uy, "z", periodic),
        _partial(ux, "z", periodic) - _partial(uz, "x", periodic),
        _partial(uy, "x", periodic) - _partial(ux, "y", periodic),
        name=u.name,
    ).transpose(*u.dims)


def strain_tensor(u, *, periodic=True):
    """Symmetric part of the velocity gradient."""
    return symmetric(gradient(cartesian(u, "c"), periodic=periodic))


def laplacian(field, *, periodic=True):
    """Componentwise Laplacian along Cartesian grid axes."""
    field = numeric_field(field, real=True)
    terms = []
    for dim in AXES:
        if dim not in field.dims or field.sizes[dim] == 1:
            continue
        if field.sizes[dim] < 3:
            raise ValueError("Laplacian requires three points on each active axis.")
        if periodic:
            dx = spacing(field, dim)
            ahead = field.roll({dim: -1}, roll_coords=False)
            behind = field.roll({dim: 1}, roll_coords=False)
            terms.append((ahead - 2 * field + behind) / dx**2)
        else:
            first = derivative(field, dim, periodic=False)
            terms.append(derivative(first, dim, periodic=False))
    return sum(terms) if terms else xr.zeros_like(field)
