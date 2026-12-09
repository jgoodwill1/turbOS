"""Cartesian rank-two tensor assembly and algebra."""

import numpy as np
import xarray as xr

from .grid import AXES, COMPONENT_DIMS, align_fields, cartesian


def create_tensor(xx, xy, xz, yy, yz, zz, name=None):
    """Assemble a symmetric tensor from six collocated scalar fields."""
    components = (xx, xy, xz, yy, yz, zz)
    if any(set(field.dims) & set(COMPONENT_DIMS) for field in components):
        raise ValueError("Tensor components must be scalar fields.")
    for field in components[1:]:
        align_fields(xx, field)
    column = xr.IndexVariable("j", list(AXES))
    rows = [(xx, xy, xz), (xy, yy, yz), (xz, yz, zz)]
    tensor = xr.concat(
        [xr.concat(row, dim=column, join="exact") for row in rows],
        dim=xr.IndexVariable("i", list(AXES)),
        join="exact",
    )
    return tensor.transpose(*xx.dims, "i", "j").rename(name)


def trace(tensor):
    """Trace of a Cartesian tensor."""
    tensor = cartesian(tensor, "i", "j")
    return sum(tensor.sel(i=axis, j=axis, drop=True) for axis in AXES)


def contract(a, b):
    """Double contraction A_ij B_ij."""
    components = ("i", "j")
    a, b = align_fields(cartesian(a, *components), cartesian(b, *components), components, components)
    return xr.dot(a, b, dim=components)


def transpose(tensor):
    """Transpose component indices while preserving the dimension order."""
    tensor = cartesian(tensor, "i", "j")
    return tensor.rename({"i": "j", "j": "i"}).transpose(*tensor.dims)


def symmetric(tensor):
    """Symmetric part of a Cartesian tensor."""
    tensor = cartesian(tensor, "i", "j")
    return 0.5 * (tensor + transpose(tensor))


def antisymmetric(tensor):
    """Antisymmetric part of a Cartesian tensor."""
    tensor = cartesian(tensor, "i", "j")
    return 0.5 * (tensor - transpose(tensor))


def deviatoric(tensor):
    """Traceless part, subtracting trace(A)*I/3."""
    tensor = cartesian(tensor, "i", "j")
    identity = xr.DataArray(
        np.eye(3, dtype=np.result_type(tensor.dtype, np.float32)),
        dims=("i", "j"),
        coords={"i": list(AXES), "j": list(AXES)},
    )
    return (tensor - trace(tensor) / 3 * identity).transpose(*tensor.dims)
