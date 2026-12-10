"""Labeled grid geometry and field alignment."""

from collections.abc import Mapping

import numpy as np
import xarray as xr

AXES = ("x", "y", "z")
COMPONENT_DIMS = ("c", "i", "j")



def is_vector(field: xr.DataArray) -> bool:
    """Return whether the DataArray has the turbOS component dimension c."""
    return "c" in field.dims
    

def require_field(field):
    """Check that a field is a DataArray."""
    if not isinstance(field, xr.DataArray):
        raise TypeError("Expected an xarray.DataArray.")


def reduction_dims(field, dims=None):
    """Validate named reduction dimensions, defaulting to active x, y, z."""
    require_field(field)
    if dims is None:
        dims = tuple(d for d in AXES if field.sizes.get(d, 0) > 1)
    else:
        dims = (dims,) if isinstance(dims, str) else tuple(dims)
    if not dims or len(set(dims)) != len(dims):
        raise ValueError("Select one or more distinct dimensions.")
    if any(field.sizes.get(d, 0) < 1 for d in dims):
        raise ValueError(f"Dimensions {dims!r} must be present and nonempty.")
    return dims


def spatial_dims(field, dims=None):
    """Return selected grid axes in order, ignoring singleton axes by default.

    Explicit axes can use any names except Cartesian component dimensions.
    Every selected axis must have at least two grid points.
    """
    dims = reduction_dims(field, dims)
    if any(d in COMPONENT_DIMS or field.sizes[d] < 2 for d in dims):
        raise ValueError("Select grid dimensions with at least two points.")
    return dims


def spacing(field, dim, *, uniform=True):
    """Return signed grid spacing from a finite, monotone 1D coordinate.

    For uniform grids, tolerate rounding of physical coordinates stored as
    float32. For nonuniform grids, return the first step after validation.
    """
    require_field(field)
    if dim not in field.coords or field.coords[dim].dims != (dim,):
        raise ValueError(f"Missing 1D coordinate {dim!r}.")
    raw = field.coords[dim].to_numpy()
    if raw.dtype.kind not in "iuf":
        raise ValueError(f"Coordinate {dim!r} must be real and numeric.")
    x = raw.astype(np.float64)
    steps = np.diff(x)
    if not steps.size or not np.isfinite(x).all() or not (
        np.all(steps > 0) or np.all(steps < 0)
    ):
        raise ValueError(f"Coordinate {dim!r} must be finite and strictly monotone.")
    if not uniform:
        return float(steps[0])

    dx = (x[-1] - x[0]) / (x.size - 1)
    roundoff = 0.0
    if raw.dtype.kind == "f":
        roundoff = float(np.max(np.abs(np.spacing(raw))))
    ideal = x[0] + np.arange(x.size) * dx
    if not np.all(np.abs(x - ideal) <= 1e-5 * abs(dx) + roundoff):
        raise ValueError(f"Coordinate {dim!r} must be uniformly spaced.")
    return float(dx)


def grid_spacing(field, dims=None, *, lengths=None):
    """Map selected axes to their spacing. Explicit positive lengths use L/N."""
    dims = spatial_dims(field, dims)
    if lengths is None:
        return {dim: spacing(field, dim) for dim in dims}
    if isinstance(lengths, Mapping):
        if set(lengths) != set(dims):
            raise ValueError("Length keys must match the selected grid dimensions.")
        lengths = [lengths[d] for d in dims]
    lengths = np.asarray(lengths, dtype=float)
    if lengths.shape != (len(dims),) or not np.all(np.isfinite(lengths) & (lengths > 0)):
        raise ValueError("Supply one positive finite domain length per grid dimension.")
    return {dim: float(length / field.sizes[dim]) for dim, length in zip(dims, lengths)}


def domain_lengths(field, dims=None):
    """Map selected axes to their periodic length N*abs(dx)."""
    return {dim: field.sizes[dim] * abs(dx) for dim, dx in grid_spacing(field, dims).items()}


def cartesian(field, *dims):
    """Reorder Cartesian component labels to x, y, z; accept positions 0, 1, 2."""
    require_field(field)
    for dim in dims:
        if field.sizes.get(dim) != 3:
            raise ValueError(f"Expected three components along {dim!r}.")
        if dim not in field.coords or np.array_equal(field[dim].values, np.arange(3)):
            field = field.assign_coords({dim: list(AXES)})
        else:
            labels = field[dim].values.tolist()
            if set(labels) != set(AXES):
                raise ValueError(f"{dim!r} must have Cartesian labels x, y, z.")
            if tuple(labels) != AXES:
                field = field.sel({dim: list(AXES)})
    return field


def align_fields(left, right, left_components=(), right_components=()):
    """Require the same sample dimensions and exact shared indexed coordinates."""
    require_field(left)
    require_field(right)
    if set(left.dims) - set(left_components) != set(right.dims) - set(right_components):
        raise ValueError("Fields must have matching non-component dimensions.")
    return xr.align(left, right, join="exact", copy=False)


def numeric_field(field, *, real=False):
    """Promote integer data for arithmetic and retain floating or complex precision."""
    require_field(field)
    if field.dtype.kind not in ("iuf" if real else "iufc"):
        expected = "real numeric" if real else "numeric"
        raise TypeError(f"Expected {expected} field data.")
    return field.astype(np.result_type(field.dtype, np.float32), copy=False)
