"""Pressure–strain interaction for collocated Cartesian plasma fields."""

import xarray as xr

from ..core.differential import derivative
from ..core.grid import AXES, align_fields, cartesian, numeric_field
from ..core.tensor import trace


def scalar_pressure(pressure):
    """Scalar pressure is one third of the trace, including in 2D3V."""
    return (trace(numeric_field(pressure, real=True)) / 3).rename("p")
