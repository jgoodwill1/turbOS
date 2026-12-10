import numpy as np
import xarray as xr

from ..core.vector import is_vector

def energy_spectrum(field: xr.DataArray, *, remove_mean=True):
    """Return the radial energy spectral density E_k as a DataArray over k.

    Use a DataArray with dimensions x, y and optional vector dimension c,
    or an array-like with shape (nx, ny) or (nx, ny, n_components).
    dx and dy are the positive spacings along x and y on a uniform grid.
    The spatial mean of each component is removed by default.
    E_k.sum("k") * E_k.attrs["dk"] equals half the spatial mean of the
    squared magnitude of the analyzed field.
    """
    attrs = getattr(field, "attrs", {})
    dx = attrs.get("dx")
    dy = attrs.get("dy")

    if not isinstance(field, xr.DataArray):
        values = np.asarray(field)
        if values.ndim not in (2, 3):
            raise ValueError("Expected shape (nx, ny) or (nx, ny, n_components).")
        field = xr.DataArray(values, dims=("x", "y", "c")[:values.ndim])

    if is_vector(field) and set(field.dims) - {"c"} == {"x", "y"}:
        field = field.transpose("x", "y", "c")
        components = (
            field.isel(c=i, drop=True) for i in range(field.sizes["c"])
        )
    elif field.ndim == 2:
        if set(field.dims) == {"x", "y"}:
            field = field.transpose("x", "y")
        components = (field,)
    else:
        raise ValueError("Vector DataArrays must have dimensions x, y, and c.")

    nx, ny = field.shape[:2]
    if min(nx, ny) < 2 or field.size == 0:
        raise ValueError("Expected nx, ny >= 2 and at least one component.")
    if field.dtype.kind not in "iufc":
        raise ValueError("Expected a numeric field.")
    if not (np.isfinite(dx) and dx > 0 and np.isfinite(dy) and dy > 0):
        raise ValueError("dx and dy must be finite and positive.")

    power = np.zeros((nx, ny))
    for component_field in components:
        component = component_field.to_numpy()
        if not np.isfinite(component).all():
            raise ValueError("Expected a finite numeric field.")

        if remove_mean:
            mean = component.mean(dtype=np.result_type(component.dtype, np.float64))
            component = component - mean
        coefficients = np.fft.fft2(component, norm="forward")
        power += np.abs(coefficients) ** 2

    kx = 2 * np.pi * np.fft.fftfreq(nx, d=dx)
    ky = 2 * np.pi * np.fft.fftfreq(ny, d=dy)
    radius = np.hypot(kx[:, None], ky[None, :])
    dk = min(abs(kx[1]), abs(ky[1]))

    # Assign each Fourier mode to the nearest radial shell center.
    shell = np.floor(radius / dk + 0.5).astype(np.intp)
    shell_power = np.bincount(shell.ravel(), weights=power.ravel())
    k = np.arange(shell_power.size) * dk

    return xr.DataArray(
        0.5 * shell_power / dk,
        dims=("k",),
        coords={"k": k},
        name="E_k",
        attrs={"dk": float(dk)},
    )