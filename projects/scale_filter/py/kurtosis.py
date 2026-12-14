# %%
from IPython import get_ipython
ipy = get_ipython()
if ipy is not None:
    ipy.run_line_magic('reload_ext', 'autoreload')
    ipy.run_line_magic('autoreload', '2')
# %%
from turbOS.io.p3d import P3D
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import xarray as xr

# %%
run = P3D(
    "/archive/tulasi/MEGARUNS_DATA_SUBSET/149p6",
    filenum="000",
)
#419
vars = ['J', 'Je','Ji','E', 'Pe', 'ue', 'Pi', 'ui', 'ne']
ds = run.load_xarray(45, variables=vars)

### Time Avg
run_rs = xr.open_dataset('../data/149p6_rs.nc')
ds_t = run_rs[vars]
ds_t.attrs = ds.attrs.copy()
ds = ds_t

# %%
from turbOS.analysis.energy_transfer import pressure_strain
PSe = pressure_strain(ds['Pe'], ds['ue'])
ds['PiDe'], ds['pthe'] = PSe['PiD'], PSe['ptheta']

PSi = pressure_strain(ds['Pi'], ds['ui'])
ds['PiDi'], ds['pthi']  = PSi['PiD'], PSi['ptheta']


ds['JE'] = (ds["J"] * ds["E"]).sum("c")
ds['JeE'] = (ds["Je"] * ds["E"]).sum("c")
ds['JiE'] = (ds["Ji"] * ds["E"]).sum("c")

# %%
def standardize(da, dims=("x", "y")):
    mean = da.mean(dim=dims)
    std = da.std(dim=dims)

    return (da - mean) / std

# %%
pide_n = standardize(ds['PiDe'])
pidi_n = standardize(ds['PiDi'])
pthe_n = standardize(ds['pthe'])
pthi_n = standardize(ds['pthi'])
JE_n = standardize(ds['JE'])
JeE_n = standardize(ds['JeE'])
JiE_n = standardize(ds['JiE'])
# %%
from turbOS.core.statistics import kurtosis

pthi_kurt = kurtosis(pthi_n)
pidi_kurt = kurtosis(pidi_n)

pthe_kurt = kurtosis(pthe_n)
pide_kurt = kurtosis(pide_n)

je_kurt = kurtosis(JE_n)

# %%
means = ds.mean()
stds = ds.std()

# %%
print(f'''pthi = {means['pthi'].values:.2e}, {stds['pthi'].values:.2e}, {pthi_kurt.values:.3f} \n
pidi = {means['PiDi'].values:.2e}, {stds['PiDi'].values:.2e}, {pidi_kurt.values:.3f}\n
pthe = {means['pthe'].values:.2e}, {stds['pthe'].values:.2e}, {pthe_kurt.values:.3f}\n
pide = {means['PiDe'].values:.2e}, {stds['PiDe'].values:.2e}, {pide_kurt.values:.3f}\n
je =   {means['JE'].values:.2e}, {stds['JE'].values:.2e}, {je_kurt.values:.3f}\n
''')