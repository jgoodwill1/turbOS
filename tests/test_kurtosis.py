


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
from turbOS.statistics.radial_sf import radial_structure_function, radial_kurtosis

# lags = np.linspace(1, 2048, 5, dtype=int)
# lags = np.unique(np.geomspace(1, (1/2) * (ds.nx), 40).astype(int))
lags = np.unique(np.geomspace(1, (1/2) * (4096), 40).astype(int))
print(lags)


from turbOS.energy_transfer.pressure_strain import pressure_strain

PSe = pressure_strain(ds['Pe'], ds['ue'])
PSi = pressure_strain(ds['Pi'], ds['ui'])

# %%

import matplotlib.pyplot as plt

fig, ax = plt.subplots(2,2, sharex = True)

for direction in ['radial', 'x', 'y']:
    method = 'direct'
    if direction == 'radial':
        method = 'auto'
    Ke_pth = radial_kurtosis(PSe.ptheta, lags, direction = direction, method = method)
    Ki_pth = radial_kurtosis(PSi.ptheta, lags, direction = direction, method = method)
    ax[0,0].plot(Ki_pth.ell, Ki_pth, marker = 's', ms = '1', label=rf'$\kappa_{{\ell, {str(direction)[0]}}}$')
    ax[0,1].plot(Ke_pth.ell, Ke_pth, marker = 's', ms = '1', label=rf'$\kappa_{{\ell, {str(direction)[0]}}}$')


for direction in ['radial', 'x', 'y']:
    method = 'direct'
    if direction == 'radial':
        method = 'auto'
    Ke_pid = radial_kurtosis(PSe.PiD, lags, direction = direction, method = method)
    Ki_pid = radial_kurtosis(PSi.PiD, lags, direction = direction, method = method)
    ax[1,0].plot(Ki_pid.ell, Ki_pid, marker = 's', ms = '1', label=rf'$\kappa_{{\ell, {str(direction)[0]}}}$')
    ax[1,1].plot(Ke_pid.ell, Ke_pid, marker = 's', ms = '1', label=rf'$\kappa_{{\ell, {str(direction)[0]}}}$')

for axs in ax[:,0]:
    axs.set_ylabel(r'$\kappa(\ell)$')

p0 = {
    'xscale': 'log',
    'xlabel': r'$\ell/d_i$',
    # 'ylabel': r'$\kappa(\ell)$',
    'xlim': (5e-2, 8e1),
    'ylim': (0, 5),
}
for axs in ax[0,:]:
    axs.set(**p0)
    axs.grid(True)
    axs.axhline(3, c = 'black', ls = '--')
    axs.legend()

p1 = {
    'xscale': 'log',
    'xlabel': r'$\ell/d_i$',
    # 'ylabel': r'$\kappa(\ell)$',
    'xlim': (5e-2, 8e1),
}
for axs in ax[1,:]:
    axs.set(**p1)
    axs.grid(True)
    axs.axhline(3, c = 'black', ls = '--')
    axs.legend()

ax[1,0].set_ylim(0,20)
ax[1,1].set_ylim(0,20)