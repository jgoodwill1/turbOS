# %%
from kea.statistics.statfunc import structure_function

%reload_ext autoreload
%autoreload 2

from turbOS.sim.p3d.p3d import P3D
import matplotlib.pyplot as plt
import xarray as xr
import numpy as np

run = P3D(
    "/archive/tulasi/MEGARUNS_DATA_SUBSET/149p6",
    filenum="000",
)
# #419
# ds = run.load_xarray(419, variables=['J', 'Ji', 'Je', 'E', 'ne', 'ni'])
# print(ds)
ds = xr.open_dataset('../data/149p6_rs.nc')
# print(ds.keys())

# %%
from turbOS.pressure_strain import pressure_strain
PSe = pressure_strain(ds['Pe'], ds['ue'])
ds['PiDe'], ds['pthe'] = PSe['PiD'], PSe['pth']

PSi = pressure_strain(ds['Pi'], ds['ui'])
ds['PiDi'], ds['pthi']  = PSi['PiD'], PSi['pth']
ds['JE'] = (ds["J"] * ds["E"]).sum("c")

# %%
dPiDi = ds['PiDi'] - np.mean(ds['PiDi'])
dPiDe = ds['PiDe'] - np.mean(ds['PiDe'])

# %%
print(dPiDi.values.shape)

# %%
# ell, sf_d = structure_function(dPiDi.values[::4], n_pt=2)
# ell, sf_d3pt = structure_function(d_field, n_pt=3)

# %%


