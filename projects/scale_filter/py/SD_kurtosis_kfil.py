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
ds = run.load_xarray(45, variables=['Pe', 'ue', 'Pi', 'ui', 'ne'])
dx, dy = ds.dx, ds.dy
# ds_t = xr.open_dataset('../data/149p6_rs.nc')
# ds = ds_t

# %%
# from turbOS.statistics.kurtosis import kurtosis
from turbOS.analysis.structure_function import structure_function_2d, radial_structure_function
lags = np.unique(np.geomspace(2, (1/2) * (4096), 20).astype(int))
print(lags)
# %%
out_dir = Path("fig")
from turbOS.core.filtering import kfilter
from turbOS.analysis.energy_transfer import pressure_strain
import matplotlib.pyplot as plt
fig, ax = plt.subplots(2, 2, layout = 'constrained')
kfs = [13, 20, 100]
for kfil in kfs:
    ds = run.load_xarray(45, variables=['Pe', 'ue', 'Pi', 'ui', 'ne'])
    ds['Pe'] = kfilter(ds['Pe'], kfil)
    ds['ue'] = kfilter(ds['ue'], kfil)
    ds['Pi'] = kfilter(ds['Pi'], kfil)
    ds['ui'] = kfilter(ds['ui'], kfil)

    PSe = pressure_strain(ds['Pe'], ds['ue'])
    PSi = pressure_strain(ds['Pi'], ds['ui'])
    PSe['PiD'].attrs.update({'dx': dx, 'dy': dy})
    PSi['PiD'].attrs.update({'dx': dx, 'dy': dy})

    sfr_PiDe = radial_structure_function(PSe.PiD, lags)
    kr_PiDe = sfr_PiDe.sel(order=4) / sfr_PiDe.sel(order=2)**2

    sfr_pthe = radial_structure_function(PSe.ptheta, lags)
    kr_pthe = sfr_pthe.sel(order=4) / sfr_pthe.sel(order=2)**2

    sfr_pthi = radial_structure_function(PSi.ptheta, lags)
    kr_pthi = sfr_pthi.sel(order=4) / sfr_pthi.sel(order=2)**2

    sfr_PiDi = radial_structure_function(PSi.PiD, lags)
    kr_PiDi = sfr_PiDi.sel(order=4) / sfr_PiDi.sel(order=2)**2

    ax[0,0].plot(kr_pthi.ell, kr_pthi, label = rf'$k_f = {kfil}$')
    ax[1,0].plot(kr_PiDi.ell, kr_PiDi, label = rf'$k_f = {kfil}$')
    ax[0,1].plot(kr_pthe.ell, kr_pthe, label = rf'$k_f = {kfil}$')
    ax[1,1].plot(kr_PiDe.ell, kr_PiDe, label = rf'$k_f = {kfil}$')



params = {
    'xscale': 'log',
    # 'yscale': 'log',
    'xlabel': r'$\ell/d_i$',
    'ylabel': r'$\kappa(\ell)$',
    # 'xlim': (0.1, 100),
    # 'ylim': (0, 5)
}

for axs in ax.flatten():
    axs.set(**params)
    axs.grid()
    axs.axhline(3, c = 'black', ls = '--')

for axs in ax[0,:]:
    axs.set_ylim(0, 5)

ax[0,0].legend(loc = 'lower right', fontsize = 'small') 
ax[0,0].set_ylabel(r'$\kappa_{p \theta_i}$')
ax[1,0].set_ylabel(r'$\kappa_{Pi\text{{-}}D_i}$')
ax[0,1].set_ylabel(r'$\kappa_{p \theta_e}$')
ax[1,1].set_ylabel(r'$\kappa_{Pi\text{{-}}D_e}$')



plt.show()