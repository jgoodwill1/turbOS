"""Curl-based plasma diagnostics."""
import xarray as xr
from ..math import curl


def vorticity(u: xr.DataArray, *, periodic=True) -> xr.DataArray:
    """Fluid vorticity, curl(u)."""
    return curl(u, periodic=periodic).rename("omega")


def current_density(B: xr.DataArray, *, mu0=1.0, periodic=True) -> xr.DataArray:
    """Magnetostatic current curl(B)/mu0; neglects displacement current.

    Default mu0=1 is appropriate only for compatible normalized units.
    """
    if mu0 <= 0:
        raise ValueError("mu0 must be positive.")
    return (curl(B, periodic=periodic) / mu0).rename("J")
