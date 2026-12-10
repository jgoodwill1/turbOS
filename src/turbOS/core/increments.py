"""Labeled field increments and physical lag geometry."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np

from .binning import radial_bin_index, radial_magnitude
from .grid import grid_spacing, numeric_field



def _periodic_difference(values, shifts, axes):
    return np.roll(values, tuple(-int(shift) for shift in shifts), axis=axes) - values


def increment(field, shifts, *, periodic=True):
    """Return f(x + lag) - f(x) for a mapping of dimensions to integer shifts.

    Coordinates refer to the unshifted sample. Nonperiodic shifts fill
    points outside the observed domain with NaN.
    """
    field = numeric_field(field)
    if any(d not in field.dims or not isinstance(s, Integral) for d, s in shifts.items()):
        raise ValueError("Supply integer shifts along existing dimensions.")
    if periodic:
        axes = tuple(field.get_axis_num(d) for d in shifts)
        values = _periodic_difference(field.data, shifts.values(), axes)
        return field.copy(data=values)
    return (field.shift({d: -int(s) for d, s in shifts.items()}) - field).assign_attrs(field.attrs)


def cell_lags(lags=None, *, max_lag=None):
    """Validate cell lags, or generate integer lags from 1 through max_lag."""
    if (lags is None) == (max_lag is None):
        raise ValueError("Supply either lags or max_lag.")
    if max_lag is not None:
        if not isinstance(max_lag, Integral) or max_lag < 1:
            raise ValueError("max_lag must be a positive integer.")
        return np.arange(1, max_lag + 1, dtype=np.intp)
    lags = np.asarray(lags)
    if (
        lags.ndim != 1
        or not lags.size
        or lags.dtype.kind not in "iuf"
        or not np.all(np.isfinite(lags))
        or np.any((lags < 0) | (lags >= np.iinfo(np.intp).max))
        or np.any(lags != np.floor(lags))
    ):
        raise ValueError("lags must be a nonempty sequence of nonnegative integer cells.")
    return lags.astype(np.intp)


def _radial_vectors(lag, steps, width, symmetric, strict):
    """Enumerate a shell by solving its bounds along the final grid axis."""
    ndim = len(steps)
    if lag == 0 and not strict:
        return np.zeros((1, ndim), dtype=np.intp)

    lo = max(0, (lag - 0.5) * width)
    hi = (lag + 0.5) * width
    if ndim == 1:
        prefix = np.empty((1, 0), dtype=np.intp)
    else:
        bounds = np.ceil(hi / steps[:-1]).astype(np.intp)
        axes = [np.arange(-n, n + 1, dtype=np.intp) for n in bounds]
        if symmetric:
            axes[0] = np.arange(bounds[0] + 1, dtype=np.intp)
        prefix = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, ndim - 1)

    r2 = np.sum((prefix * steps[:-1]) ** 2, axis=1)
    keep = r2 <= hi**2
    prefix, r2 = prefix[keep], r2[keep]
    lower = np.maximum(0, np.floor(np.sqrt(np.maximum(0, lo**2 - r2)) / steps[-1]) - 1)
    upper = np.ceil(np.sqrt(np.maximum(0, hi**2 - r2)) / steps[-1]) + 1
    lower, upper = lower.astype(np.intp), upper.astype(np.intp)
    count = upper - lower + 1
    starts = np.cumsum(count) - count
    last = np.repeat(lower - starts, count) + np.arange(count.sum(), dtype=np.intp)
    positive = np.column_stack((np.repeat(prefix, count, axis=0), last))
    negative = positive[last > 0].copy()
    negative[:, -1] *= -1
    vectors = np.concatenate((positive, negative), axis=0)
    radius = radial_magnitude(*(vectors * steps).T)
    if strict:
        keep = np.abs(radius - lag * width) < width / 2
    else:
        keep = radial_bin_index(radius, width) == lag
    if symmetric:
        first_nonzero = np.argmax(vectors != 0, axis=1)
        keep &= vectors[np.arange(len(vectors)), first_nonzero] >= 0
    return vectors[keep]


@dataclass(frozen=True)
class LagGeometry:
    """Physical lag centers and integer shift vectors on a uniform grid."""

    dims: tuple
    lags: np.ndarray
    ell: np.ndarray
    vectors: tuple

    def coords(self):
        """Coordinates shared by real-space diagnostics."""
        return {
            "ell": self.ell,
            "lag_cells": ("ell", self.lags),
            "n_vectors": ("ell", [len(vectors) for vectors in self.vectors]),
        }


def lag_geometry(field, lags=None, *, max_lag=None, dims=None, direction="radial",
                 bin_width=None, symmetric=True, strict=False):
    """Build radial shells or directional shifts on selected grid axes.

    Radial lags use the first selected spacing, or an explicit physical bin
    width. Directional lags use the length of one step in the chosen axis
    or integer direction vector. With symmetric=True, retain one member of
    each +/- pair in radial shells.
    """
    lags = cell_lags(lags, max_lag=max_lag)
    geometry = grid_spacing(field, dims)
    dims = tuple(geometry)
    steps = np.abs(list(geometry.values()))

    if isinstance(direction, str) and direction == "radial":
        width = steps[0] if bin_width is None else float(bin_width)
        if not np.isfinite(width) or width <= 0:
            raise ValueError("bin_width must be positive and finite.")
        vectors = tuple(_radial_vectors(lag, steps, width, symmetric, strict) for lag in lags)
        return LagGeometry(dims, lags, lags * width, vectors)
    if bin_width is not None:
        raise ValueError("bin_width is specific to radial shells.")
    if isinstance(direction, str):
        if direction not in dims:
            raise ValueError(f"direction must be 'radial', a dimension in {dims}, or an integer vector.")
        step = np.asarray([int(d == direction) for d in dims])
    else:
        step = np.asarray(direction)
        if step.shape != steps.shape or step.dtype.kind not in "iu" or not np.any(step):
            raise ValueError("Direction must have one integer entry per grid axis and be nonzero.")
    vectors = tuple(np.asarray([lag * step], dtype=np.intp) for lag in lags)
    return LagGeometry(dims, lags, lags * np.linalg.norm(step * steps), vectors)


def _sample_periodic(values, shifts, *, centered=False):
    """Sample a lag map at integer offsets using circular indexing."""
    shape = np.asarray(values.shape)
    if centered:
        shifts = shifts + shape // 2
    return values[tuple((shifts % shape).T)]
