"""Pressure–strain interaction for collocated Cartesian plasma fields."""
import xarray as xr

from .._core import AXES, align_fields, cartesian, zero
from ..math import derivative, trace


def pressure_strain(P: xr.DataArray, u: xr.DataArray, *, periodic=True) -> xr.Dataset:
    """Calculate ptheta = -p*div(u), PiD = -Pi:D, and PS = ptheta + PiD.

    P has Cartesian component dimensions (i, j), and u has (c,).
    P is assumed symmetric; p = trace(P)/3, including in 2.5D.
    Missing or singleton spatial directions contribute zero derivatives.
    Each velocity derivative is computed once using the shared derivative
    operator. Symmetry and tracelessness of Pi allow contraction with
    the velocity gradient directly, without constructing D or the full Pi.
    """
    P = cartesian(P, "i", "j")
    u = cartesian(u, "c").rename(c="i")
    P, u = align_fields(P, u, ("i", "j"), ("i",))

    p = trace(P) / 3
    theta = PiD = None

    for a in AXES:
        if a not in u.dims or u.sizes[a] == 1:
            continue

        du = derivative(u, a, periodic=periodic)
        div = du.sel(i=a, drop=True)
        Pi = P.sel(j=a, drop=True) - p * (P.i == a)
        term = -xr.dot(Pi, du, dim="i")

        theta = div if theta is None else theta + div
        PiD = term if PiD is None else PiD + term

    if theta is None:
        theta = PiD = zero(p)

    ptheta = -p * theta
    PS = ptheta + PiD

    return xr.Dataset({"PS": PS, "ptheta": ptheta, "PiD": PiD})
