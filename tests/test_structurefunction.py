


# %%
%reload_ext autoreload
%autoreload 2

from turbOS.io.p3d import P3D
import matplotlib.pyplot as plt
import numpy as np
# %%
import xarray as xr
run = P3D(
    "/archive/tulasi/MEGARUNS_DATA_SUBSET/149p6",
    filenum="000",
)
#419
ds = run.load_xarray(419, variables=['Pe', 'ue', 'Pi', 'ui'])
# ds = xr.open_dataset('~/turbOS/projects/scale_filter/data/149p6_rs.nc')
# print(ds)
# %%
from turbOS.statistics.kurtosis import kurtosis
from turbOS.statistics.structure_function import structure_function

# lags = np.linspace(1, 2048, 5, dtype=int)
lags = np.unique(np.geomspace(1, (1/2) * (4096), 30).astype(int))
print(lags)

from turbOS.diagnostics.pressure_strain import pressure_strain

PSe = pressure_strain(ds['Pe'], ds['ue'])
PSi = pressure_strain(ds['Pi'], ds['ui'])

# %%

import matplotlib.pyplot as plt

fig, ax = plt.subplots()

for direction in ['x', 'y']:
    sf = structure_function(PSe.ptheta, lags, orders = (2,), direction=direction)
    ax.plot(sf.sel(order = 2).ell, sf.sel(order = 2), label=str(direction))

params = {
    'xscale': 'log',
    'yscale': 'log',
    'xlabel': r'$\ell/d_i$',
    'ylabel': r'$S_2(\ell)$',
    'xlim': (0.1, 100),
    'ylim': (1e-1, 2e-1)
}

ax.set(**params)

plt.show()