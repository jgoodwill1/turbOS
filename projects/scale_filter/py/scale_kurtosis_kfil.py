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
run_rs = xr.open_dataset('../data/149p6_rs.nc')

# %%
# from turbOS.statistics.kurtosis import kurtosis
from turbOS.analysis.structure_function import structure_function_2d, radial_structure_function
lags = np.unique(np.geomspace(2, (1/2) * (4096), 20).astype(int))
print(lags)
# %%

from turbOS.core.filtering import kfilter
from turbOS.analysis.energy_transfer import pressure_strain
import matplotlib.pyplot as plt
fig, ax = plt.subplots(2, 2, layout = 'constrained')
kfs = [13, 20, 100]

for kfil in kfs:
    ds = run.load_xarray(45, variables=[])
    ds_t = run_rs[['Pe', 'ue', 'Pi', 'ui', 'ne']]
    ds_t.attrs = ds.attrs.copy()
    ds = ds_t
    ds['Pe'] = kfilter(ds['Pe'], kfil)
    ds['ue'] = kfilter(ds['ue'], kfil)
    ds['Pi'] = kfilter(ds['Pi'], kfil)
    ds['ui'] = kfilter(ds['ui'], kfil)

    PSe = pressure_strain(ds['Pe'], ds['ue'])
    PSi = pressure_strain(ds['Pi'], ds['ui'])
    for name in PSe.data_vars:
        PSe[name].attrs = ds.attrs.copy()
        PSi[name].attrs = ds.attrs.copy()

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
fig.savefig(fig_dir / "scale_kurtosis_filter.png", dpi=300, bbox_inches="tight")