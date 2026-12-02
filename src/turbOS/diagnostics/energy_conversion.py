"""Electromagnetic work on plasma."""
import xarray as xr
from ..math import dot


def electric_work(J: xr.DataArray, E: xr.DataArray) -> xr.DataArray:
    """Return J·E (positive for field-to-particle energy transfer)."""
    return dot(J, E).rename("JE")
