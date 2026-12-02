"""Shared Cartesian data conventions and validation."""
import numpy as np
import xarray as xr

AXES = ("x", "y", "z")


def cartesian(f, *dims):
    """Normalize component labels to x, y, z; accept positional 0, 1, 2."""
    if not isinstance(f, xr.DataArray):
        raise TypeError("Expected an xarray.DataArray.")
    for d in dims:
        if f.sizes.get(d) != 3:
            raise ValueError(f"Expected three components along {d!r}.")
        if d not in f.coords or np.array_equal(f[d].values, np.arange(3)):
            f = f.assign_coords({d: list(AXES)})
        elif tuple(f[d].values) == AXES:
            continue
        elif set(f[d].values.tolist()) == set(AXES):
            f = f.sel({d: list(AXES)})
        else:
            raise ValueError(f"{d!r} must have Cartesian labels x, y, z.")
    return f


def spatial_dims(f, dims=None):
    """Return the selected spatial dimensions, in Cartesian order by default."""
    dims = tuple(d for d in AXES if d in f.dims and f.sizes[d] > 1) if dims is None else ((dims,) if isinstance(dims, str) else tuple(dims))
    if not dims or len(set(dims)) != len(dims) or any(d not in AXES or d not in f.dims or f.sizes[d] < 2 for d in dims):
        raise ValueError("Select non-singleton Cartesian spatial dimensions.")
    return dims


def spacing(f, dim, *, uniform=True):
    """Validate a numeric, strictly monotonic, one-dimensional grid."""
    if dim not in f.coords or f[dim].dims != (dim,):
        raise ValueError(f"Missing 1D coordinate {dim!r}.")
    x = f[dim].to_numpy()
    if not np.issubdtype(x.dtype, np.number) or np.iscomplexobj(x):
        raise ValueError(f"Coordinate {dim!r} must be real and numeric.")
    dx = np.diff(x.astype(np.float64))
    if not dx.size or not np.all(np.isfinite(dx)) or not (np.all(dx > 0) or np.all(dx < 0)):
        raise ValueError(f"Coordinate {dim!r} must be strictly monotonic and finite.")
    if uniform and not np.allclose(dx, dx[0], rtol=1e-5, atol=0):
        raise ValueError(f"Coordinate {dim!r} must be uniformly spaced.")
    return float(dx[0])


def align_fields(a, b, a_components=(), b_components=()):
    """Require matching non-component dimensions and exact indexed coordinates."""
    if set(a.dims) - set(a_components) != set(b.dims) - set(b_components):
        raise ValueError("Fields must have matching non-component dimensions.")
    return xr.align(a, b, join="exact", copy=False)


def zero(f):
    """Floating zero field, preserving coordinates and lazy backing arrays."""
    return xr.zeros_like(f, dtype=np.result_type(f.dtype, np.float32))


def real_numeric(f):
    if not np.issubdtype(f.dtype, np.number) or np.issubdtype(f.dtype, np.complexfloating):
        raise TypeError("Expected real numeric field data.")
    return f.astype(np.result_type(f.dtype, np.float32), copy=False)
