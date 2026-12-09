import numpy as np

from ..core.differential import curl
from ..core.vector import dot

def vorticity(u, *, periodic=True):
    """Fluid vorticity curl(u)."""
    return curl(u, periodic=periodic).rename("omega")


def current_density(B, *, mu0=1.0, periodic=True):
    """Magnetostatic current curl(B)/mu0 in the supplied unit system."""
    if not np.isfinite(mu0) or mu0 <= 0:
        raise ValueError("mu0 must be finite and positive.")
    return (curl(B, periodic=periodic) / mu0).rename("J")
