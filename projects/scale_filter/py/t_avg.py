# %%
%load_ext autoreload
%autoreload 2
from turbOS.sim.p3d.p3d import P3D
import xarray as xr
import numpy as np

# %%
run = P3D(
    "/archive/tulasi/149p6_rs",
    filenum="000",
)
nslice = np.arange(run.numslices)
print(nslice)

# %%
from turbOS.analysis. import time_average

avg = time_average(
    run,
    nslice,
    variables='all',
)

# %%
print(avg['E'])

# %%
avg.to_netcdf('/home/goodwill/turbOS/projects/scale_filter/data/149p6_rs.nc')

# %%
new =  xr.open_dataset("../data/149p6_rs.nc")
print(new)


