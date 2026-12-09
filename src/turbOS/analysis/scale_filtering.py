"""Reusable scale scans for pressure–strain and electromagnetic work."""

import numpy as np
import xarray as xr

from ..core.filtering import coarse_grain, favre_filter
from .energy_transfer import pressure_strain, JdE


def filtered_pressure_strain(P, u, ell, *, rho=None, kind="boxcar", dims=None, periodic=True):
    """Resolved pressure–strain of filtered P and filtered velocity.

    Supply rho to Favre-filter velocity. Pressure is always filtered
    componentwise with the ordinary spatial filter.
    """
    options = {"kind": kind, "dims": dims, "periodic": periodic}
    P_bar = coarse_grain(P, ell, **options)
    u_resolved = (
        coarse_grain(u, ell, **options) if rho is None else favre_filter(u, rho, ell, **options)
    )
    return pressure_strain(P_bar, u_resolved, periodic=periodic).assign_attrs(
        filter_width=float(ell), filter_kind=kind, velocity_filter="ordinary" if rho is None else "Favre"
    )


def filtered_JdE(J, E, rho, ell, *, kind="boxcar", dims=None, periodic=True):
    """Return the scale-filtering project's species electromagnetic terms.

    JE_resolved = J_bar·E_bar, Pi_bb = -J_bar·(E_tilde - E_bar), and
    Lambda_ub = Pi_bb - JE_resolved. Tilde denotes density weighting by
    the same species' rho (use positive species number or mass density).
    """
    options = {"kind": kind, "dims": dims, "periodic": periodic}
    J_bar = coarse_grain(J, ell, **options)
    E_bar = coarse_grain(E, ell, **options)
    E_tilde = favre_filter(E, rho, ell, **options)
    resolved = JdE(J_bar, E_bar)
    pi_bb = -JdE(J_bar, E_tilde - E_bar)
    return xr.Dataset(
        {"JE_resolved": resolved, "Pi_bb": pi_bb, "Lambda_ub": pi_bb - resolved},
        attrs={"filter_width": float(ell), "filter_kind": kind},
    )


def subscale_electric_work(J, E, ell, **kwargs):
    """Return the unweighted covariance overline(J·E) - J_bar·E_bar."""
    full = coarse_grain(JdE(J, E), ell, **kwargs)
    resolved = JdE(coarse_grain(J, ell, **kwargs), coarse_grain(E, ell, **kwargs))
    return (full - resolved).rename("JE_subfilter")
