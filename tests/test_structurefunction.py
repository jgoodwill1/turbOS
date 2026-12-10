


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
ds = run.load_xarray(45, variables=['Pe', 'ue', 'Pi', 'ui'])
dx, dy = ds.dx, ds.dy
# ds_t = xr.open_dataset('~/turbOS/projects/scale_filter/data/149p6_rs.nc')
# ds = ds_t
# print(ds)
# %%
# from turbOS.statistics.kurtosis import kurtosis
from turbOS.analysis.structure_function import structure_function_2d, radial_structure_function
# from turbOS.analysis.structure_function import structure_function

# lags = np.linspace(1, 2048, 5, dtype=int)
lags = np.unique(np.geomspace(2, (1/2) * (4096), 50).astype(int))
print(lags)
# %%
from turbOS.analysis.energy_transfer import pressure_strain
PSe = pressure_strain(ds['Pe'], ds['ue'])
PSi = pressure_strain(ds['Pi'], ds['ui'])
PSe['PiD'].attrs.update({'dx': dx, 'dy': dy})
PSi['PiD'].attrs.update({'dx': dx, 'dy': dy})

# %%
orders = [2,4]
sfx = structure_function_2d(PSe.PiD, lags, orders, dims="x", method = 'fft')
sfy = structure_function_2d(PSe.PiD, lags, orders, dims="y", method = 'fft')
kx = sfx.sel(order=4) / sfx.sel(order=2)**2
ky = sfy.sel(order=4) / sfy.sel(order=2)**2

sfr = radial_structure_function(PSe.PiD, lags)
kr = sfr.sel(order=4) / sfr.sel(order=2)**2

# kurtosis.plot(x="ell")

# %%

import matplotlib.pyplot as plt

fig, ax = plt.subplots()
ax.plot(kr.ell, kr, label = 'kr')
ax.plot(kr.ell, (kx + ky)/2, label = 'kx + ky/2')
# ax.plot(kx.ell, kx, label = 'kx')
# ax.plot(ky.ell, ky, label = 'ky')
ax.legend()

params = {
    'xscale': 'log',
    # 'yscale': 'log',
    'xlabel': r'$\ell/d_i$',
    'ylabel': r'$\kappa(\ell)$',
    # 'xlim': (0.1, 100),
    # 'ylim': (0, 5)
}

ax.set(**params)

plt.show()