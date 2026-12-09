"""Pressure–strain interaction and JdE for collocated Cartesian plasma fields."""
import numpy as np
import xarray as xr
from ..core.differential import curl
from ..core.vector import dot
from ..core.differential import derivative
from ..core.grid import AXES, align_fields, cartesian, numeric_field
from ..core.tensor import trace
from .pressure import scalar_pressure

def JdE(J, E):
    """Return J·E, positive for field-to-particle energy transfer."""
    return dot(J, E).rename("JE")


def pressure_strain(P, u, *, periodic=True):
    """Return PS = -P:grad(u), ptheta = -p*div(u), and PiD = -Pi:D.

    P is symmetric with component axes i and j. Velocity components lie
    on c. Each velocity derivative is reused for both terms. Missing and
    singleton spatial axes contribute zero.
    """
    P = numeric_field(cartesian(P, "i", "j"), real=True)
    u = numeric_field(cartesian(u, "c"), real=True).rename(c="i")
    P, u = align_fields(P, u, ("i", "j"), ("i",))

    pressure = scalar_pressure(P)
    theta = xr.zeros_like(pressure)
    PiD = xr.zeros_like(pressure)
    for axis in AXES:
        if u.sizes.get(axis, 0) < 2:
            continue
        partial = derivative(u, axis, periodic=periodic)
        theta = theta + partial.sel(i=axis, drop=True)
        deviatoric_column = P.sel(j=axis, drop=True) - pressure * (P.i == axis)
        PiD = PiD - xr.dot(deviatoric_column, partial, dim="i")

    ptheta = -pressure * theta
    return xr.Dataset({"PS": ptheta + PiD, "ptheta": ptheta, "PiD": PiD})
