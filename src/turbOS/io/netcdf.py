"""Read and write labeled xarray datasets in NetCDF."""

import numpy as np
import xarray as xr


def open_netcdf(path, **kwargs):
    """Open a dataset. Use a context manager or call close when finished."""
    return xr.open_dataset(path, **kwargs)


def _netcdf_attrs(attrs):
    return {
        key: int(value) if isinstance(value, (bool, np.bool_)) else value
        for key, value in attrs.items()
    }


def save_netcdf(data, path, **kwargs):
    """Write a Dataset or DataArray, encoding scalar boolean attrs as integers."""
    if not isinstance(data, (xr.Dataset, xr.DataArray)):
        raise TypeError("Expected an xarray.Dataset or DataArray.")
    data = data.copy(deep=False)
    data.attrs = _netcdf_attrs(data.attrs)
    for coord in data.coords.values():
        coord.attrs = _netcdf_attrs(coord.attrs)
    if isinstance(data, xr.Dataset):
        for variable in data.data_vars.values():
            variable.attrs = _netcdf_attrs(variable.attrs)
    return data.to_netcdf(path, **kwargs)
