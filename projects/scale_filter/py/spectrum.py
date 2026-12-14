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
vars = ['B', 'E', 'ue', 'ui']
ds = run.load_xarray(45, variables=vars)

### Time Avg
run_rs = xr.open_dataset('../data/149p6_rs.nc')
ds_t = run_rs[vars]
ds_t.attrs = ds.attrs.copy()
for name in ds_t.data_vars:
    ds_t[name].attrs = ds.attrs.copy()

from turbOS.analysis.spectra import energy_spectrum
from turbOS.core.filtering import kfilter

kf = 50
Eb = energy_spectrum(ds.B)
Ee = energy_spectrum(ds.E)
Eue = energy_spectrum(ds.ue)
Eui = energy_spectrum(ds.ui)

Eb_t = energy_spectrum(ds_t.B)
Ee_t = energy_spectrum(ds_t.E)
Eue_t = energy_spectrum(ds_t.ue)
Eui_t = energy_spectrum(ds_t.ui)


# %%
import matplotlib.ticker as ticker

fig, ax = plt.subplots()

ax.tick_params(
    axis="both",
    which="both",
    direction="in",
    top=True,
    right=True,
    bottom=True,
    left=True
)


ax.loglog(Eb.k, Eb, c = 'blue', ls = '--',label = rf'$B$')
ax.loglog(Ee.k, Ee, c = 'gray', ls = '--',label = rf'$E$')
ax.loglog(Eue.k, Eue, c = 'red', ls = '--',label = rf'$u_e$')
ax.loglog(Eui.k, Eui, c = 'green', ls = '--',label = rf'$u_i$')

ax.loglog(Eb_t.k, Eb_t, c = 'darkblue', ls = '-',label = rf'$\langle B \rangle_t$')
ax.loglog(Ee_t.k, Ee_t, c = 'black', ls = '-',label = rf'$\langle E \rangle_t$')
ax.loglog(Eue_t.k, Eue_t, c = 'darkred', ls = '-',label = rf'$\langle u_e \rangle_t$')
ax.loglog(Eui_t.k, Eui_t, c = 'darkgreen', ls = '-',label = rf'$\langle u_i \rangle_t$')

ax.set_xlim(4e-2, 1e2)
ax.set_ylim(1e-12, 1e0)
ax.legend(ncols = 2, loc = 'lower left', fontsize = 14)
ax.set_xlabel(r'$kd_i$')
ax.set_ylabel(r'$E(kd_i)$')

from matplotlib.ticker import LogLocator

for axis in (ax.xaxis, ax.yaxis):
    axis.set_major_locator(LogLocator(base=10, numticks=100))
    axis.set_minor_locator(LogLocator(base=10, subs=range(2, 10), numticks=100))


fig.savefig('../fig/es.png', dpi = 300)
fig.show()