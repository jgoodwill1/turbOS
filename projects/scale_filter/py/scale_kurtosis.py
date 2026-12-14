# %%
from IPython import get_ipython
ipy = get_ipython()
if ipy is not None:
    ipy.run_line_magic('reload_ext', 'autoreload')
    ipy.run_line_magic('autoreload', '2')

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
vars = ['Pe', 'ue', 'Pi', 'ui', 'ne']
ds = run.load_xarray(45, variables=vars)
run_rs = xr.open_dataset('../data/149p6_rs.nc')
ds_t = run_rs[vars]
ds_t.attrs = ds.attrs.copy()
ds = ds_t

# %%
# from turbOS.statistics.kurtosis import kurtosis
from turbOS.analysis.structure_function import structure_function_2d, radial_structure_function
lags = np.unique(np.geomspace(2, (1/2) * (4096), 50).astype(int))
print(lags)
# %%
from turbOS.analysis.energy_transfer import pressure_strain
PSe = pressure_strain(ds['Pe'], ds['ue'])
PSi = pressure_strain(ds['Pi'], ds['ui'])
for name in PSe.data_vars:
    PSe[name].attrs = ds.attrs.copy()
    PSi[name].attrs = ds.attrs.copy()


# %%
orders = [2,4]
sfx_PiDe = structure_function_2d(PSe.PiD, lags, orders, dims="x", method = 'fft')
sfy_PiDe = structure_function_2d(PSe.PiD, lags, orders, dims="y", method = 'fft')
sfr_PiDe = radial_structure_function(PSe.PiD, lags)

kx_PiDe = sfx_PiDe.sel(order=4) / sfx_PiDe.sel(order=2)**2
ky_PiDe = sfy_PiDe.sel(order=4) / sfy_PiDe.sel(order=2)**2
kr_PiDe = sfr_PiDe.sel(order=4) / sfr_PiDe.sel(order=2)**2

# %%
orders = [2,4]
sfx_pthe = structure_function_2d(PSe.ptheta, lags, orders, dims="x", method = 'fft')
sfy_pthe = structure_function_2d(PSe.ptheta, lags, orders, dims="y", method = 'fft')
sfr_pthe = radial_structure_function(PSe.ptheta, lags)

kx_pthe = sfx_pthe.sel(order=4) / sfx_pthe.sel(order=2)**2
ky_pthe = sfy_pthe.sel(order=4) / sfy_pthe.sel(order=2)**2
kr_pthe = sfr_pthe.sel(order=4) / sfr_pthe.sel(order=2)**2

# %%
orders = [2,4]
sfx_pthi = structure_function_2d(PSi.ptheta, lags, orders, dims="x", method = 'fft')
sfy_pthi = structure_function_2d(PSi.ptheta, lags, orders, dims="y", method = 'fft')
sfr_pthi = radial_structure_function(PSi.ptheta, lags)

kx_pthi = sfx_pthi.sel(order=4) / sfx_pthi.sel(order=2)**2
ky_pthi = sfy_pthi.sel(order=4) / sfy_pthi.sel(order=2)**2
kr_pthi = sfr_pthi.sel(order=4) / sfr_pthi.sel(order=2)**2

# %%
orders = [2,4]
sfx_PiDi = structure_function_2d(PSi.PiD, lags, orders, dims="x", method = 'fft')
sfy_PiDi = structure_function_2d(PSi.PiD, lags, orders, dims="y", method = 'fft')
sfr_PiDi = radial_structure_function(PSi.PiD, lags)

kx_PiDi = sfx_PiDi.sel(order=4) / sfx_PiDi.sel(order=2)**2
ky_PiDi = sfy_PiDi.sel(order=4) / sfy_PiDi.sel(order=2)**2
kr_PiDi = sfr_PiDi.sel(order=4) / sfr_PiDi.sel(order=2)**2
# %%

import matplotlib.pyplot as plt

out_dir = Path("fig")

fig, ax = plt.subplots(2, 2, sharex = True)
ax[0,0].plot(kr_pthi.ell, kr_pthi, label = r'$\kappa_{r}$')
ax[0,0].plot(kx_pthi.ell, kx_pthi, label = r'$\kappa_{x}$')
ax[0,0].plot(ky_pthi.ell, ky_pthi, label = r'$\kappa_{y}$')


ax[1,0].plot(kr_PiDi.ell, kr_PiDi)
ax[1,0].plot(kx_PiDi.ell, kx_PiDi)
ax[1,0].plot(ky_PiDi.ell, ky_PiDi)

ax[0,1].plot(kr_pthe.ell, kr_pthe)
ax[0,1].plot(kx_pthe.ell, kx_pthe)
ax[0,1].plot(ky_pthe.ell, ky_pthe)

ax[1,1].plot(kr_PiDe.ell, kr_PiDe)
ax[1,1].plot(kx_PiDe.ell, kx_PiDe)
ax[1,1].plot(ky_PiDe.ell, ky_PiDe)



params = {
    'xscale': 'log',
    # 'yscale': 'log',
    # 'xlabel': r'$\ell/d_i$',
    # 'ylabel': r'$\kappa(\ell)$',
    # 'xlim': (0.1, 100),
    # 'ylim': (0, 5)
}

ttls = [r'$p \theta_i$',
        r'$p \theta_e$',
        r'$Pi\text{-}D_i$',
        r'$Pi\text{-}D_e$']
ax[0,0].legend()
for i, axs in enumerate(ax.flatten()):
    axs.set(**params)
    # axs.legend()
    axs.grid()
    axs.axhline(3, c = 'black', ls = '--')
    axs.set_title(ttls[i])

for axs in ax[0,:]:
    axs.set_ylim(0, 5)
    
for axs in ax[:,0]:
    axs.set_ylabel(r'$\kappa(\ell)$')

for axs in ax[1,:]:
    axs.set_xlabel(r'$\ell/d_i$')
    

# %%
fig_dir = Path("~/turbOS/projects/scale_filter/fig").expanduser()
fig.savefig(fig_dir / "scale_kurtosis_tavg.png", dpi=300, bbox_inches="tight")