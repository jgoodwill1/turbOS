"""Cartesian vector assembly and algebra."""

import numpy as np
import xarray as xr

from .grid import AXES, COMPONENT_DIMS, align_fields, cartesian, numeric_field


def create_vector(x, y, z, name=None):
    """Assemble three collocated scalar fields along the Cartesian c dimension."""
    if any(set(field.dims) & set(COMPONENT_DIMS) for field in (x, y, z)):
        raise ValueError("Vector components must be scalar fields.")
    x, y = align_fields(x, y)
    x, z = align_fields(x, z)
    vector = xr.concat([x, y, z], dim=xr.IndexVariable("c", list(AXES)), join="exact")
    return vector.transpose(*x.dims, "c").rename(name)


def is_vector(field: xr.DataArray) -> bool:
    """Return whether the field has a vector component dimension."""
    return "c" in field.dims

def dot(a, b):
    """Bilinear Cartesian dot product."""
    a, b = align_fields(cartesian(a, "c"), cartesian(b, "c"), ("c",), ("c",))
    return xr.dot(a, b, dim="c")


def cross(a, b):
    """Cartesian vector cross product."""
    a, b = align_fields(cartesian(a, "c"), cartesian(b, "c"), ("c",), ("c",))
    return xr.cross(a, b, dim="c").transpose(*a.dims)


def magnitude(a):
    """Euclidean vector magnitude, including for complex-valued components."""
    a = numeric_field(cartesian(a, "c"))
    return np.sqrt((abs(a) ** 2).sum("c", skipna=False))


def normalize(a):
    """Cartesian unit vector; zero magnitude yields NaN."""
    a = cartesian(a, "c")
    norm = magnitude(a)
    return a / norm.where(norm > 0)


def outer(a, b):
    """Outer product a_i b_j."""
    a, b = align_fields(cartesian(a, "c"), cartesian(b, "c"), ("c",), ("c",))
    return (a.rename(c="i") * b.rename(c="j")).transpose(..., "i", "j")
