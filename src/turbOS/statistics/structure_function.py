"""Direct absolute increment moments on periodic x-y grids."""
from operator import index

import numpy as np
import xarray as xr

from .._core import spacing
from ..fields import increment, squared_magnitude


def structure_function(field, lags, orders=(2, 4), direction="radial"):
    """Average |delta f|**p over x,y and over offsets in each shell.

    Lags are nonnegative cell counts. For radial shells the width is |dx|
    and both edges are excluded. A directional integer pair specifies the
    grid offset per lag. Unreduced dimensions (e.g. time) are retained.
    """
    lags = np.asarray(lags)
    if (lags.ndim != 1 or not lags.size or lags.dtype.kind not in "iuf"
            or not np.isfinite(lags).all() or (lags < 0).any()
            or (lags != np.floor(lags)).any()):
        raise ValueError("lags must be a nonempty sequence of nonnegative integer cells")
    lags = lags.astype(int)
    orders = list(orders)
    if not orders or any(not np.isfinite(p) or p <= 0 for p in orders):
        raise ValueError("orders must be positive and finite")
    dx, dy = (abs(spacing(field, d)) for d in ("x", "y"))
    if isinstance(direction, str) and direction == "radial":
        mx = int(lags.max())
        my = int(np.ceil((mx + 0.5)*dx/dy))
        ix, iy = np.meshgrid(np.arange(-mx, mx+1), np.arange(-my, my+1))
        radius = np.hypot(ix*dx, iy*dy)
        ells = lags*dx

        def offsets(lag):
            mask = abs(radius - lag*dx) < dx/2
            return zip(ix[mask], iy[mask])
    else:
        if isinstance(direction, str):
            if direction not in ("x", "y"):
                raise ValueError("direction must be radial, x, y, or an integer pair")
            direction = (1, 0) if direction == "x" else (0, 1)
        ux, uy = map(index, direction)
        ells = lags*np.hypot(ux*dx, uy*dy)

        def offsets(lag):
            return [(ux*lag, uy*lag)]

    moments = []
    for lag in lags:
        total = None
        for count, (ix_cell, iy_cell) in enumerate(offsets(lag), start=1):
            delta = increment(field, x=ix_cell, y=iy_cell)
            q = squared_magnitude(delta, skipna=True)
            values = [(q**(p/2)).mean(("x", "y"), skipna=True) for p in orders]
            sample = xr.concat(values, dim=xr.IndexVariable("order", orders))
            total = sample if total is None else total + sample
        moments.append(total / count)
    sf = xr.concat(moments, dim=xr.IndexVariable("ell", ells))
    return sf.transpose(..., "order", "ell").rename("structure_function")
