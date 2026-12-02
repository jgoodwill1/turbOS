"""Cartesian rank-two tensor algebra."""
import numpy as np
import xarray as xr
from .._core import AXES, cartesian, align_fields


def trace(A: xr.DataArray) -> xr.DataArray:
    """Trace of a Cartesian tensor."""
    A = cartesian(A, "i", "j")
    return sum(A.sel(i=a, j=a, drop=True) for a in AXES)


def contract(A: xr.DataArray, B: xr.DataArray) -> xr.DataArray:
    """Double contraction A_ij B_ij."""
    A, B = align_fields(cartesian(A, "i", "j"), cartesian(B, "i", "j"), ("i", "j"), ("i", "j"))
    return xr.dot(A, B, dim=["i", "j"])


def transpose(A: xr.DataArray) -> xr.DataArray:
    """Transpose tensor components without reversing spatial axes."""
    A = cartesian(A, "i", "j")
    return A.rename({"i": "j", "j": "i"}).transpose(*A.dims)


def symmetric(A: xr.DataArray) -> xr.DataArray:
    """Symmetric part of a tensor."""
    A = cartesian(A, "i", "j")
    return 0.5 * (A + transpose(A))


def antisymmetric(A: xr.DataArray) -> xr.DataArray:
    """Antisymmetric part of a tensor."""
    A = cartesian(A, "i", "j")
    return 0.5 * (A - transpose(A))


def deviatoric(A: xr.DataArray) -> xr.DataArray:
    """Traceless part, A - tr(A) I/3 (three velocity components)."""
    A = cartesian(A, "i", "j")
    I = xr.DataArray(np.eye(3, dtype=np.result_type(A.dtype, np.float32)), dims=("i", "j"), coords={"i": list(AXES), "j": list(AXES)})
    return (A - trace(A) * I / 3).transpose(*A.dims)
