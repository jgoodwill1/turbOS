# %%
from IPython import get_ipython
ipy = get_ipython()
if ipy is not None:
    ipy.run_line_magic('reload_ext', 'autoreload')
    ipy.run_line_magic('autoreload', '2')
# %%
import turbOS as tb
import xarray as xr
import numpy as np

PATH = "/archive/tulasi/MEGARUNS_DATA_SUBSET/149p6"

run = tb.io.P3D(PATH)
ds = run.snapshot(40, variables=['Pe', 'ue', 'Pi', 'ui'])
# ds_t = xr.open_dataset('~/turbOS/projects/scale_filter/data/149p6_rs.nc')
# ds = ds_t


# # %%

# from turbOS.core.filtering import kfilter

# kf = 13
# ds['Pe'] = kfilter(ds.Pe, kf)
# ds['ue'] = kfilter(ds.ue, kf)
# ds['Pi'] = kfilter(ds.Pi, kf)
# ds['ui'] = kfilter(ds.ui, kf)


# %%
from turbOS.analysis import pressure_strain
pse = pressure_strain(ds.Pe, ds.ue)
psi = pressure_strain(ds.Pi, ds.ui)
# %%
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
f, ax = plt.subplots(2,2, figsize = (12, 10), sharey= True)

cm = plt.colormaps["seismic"]

extent = [ds.x.min(), ds.x.max(), ds.y.min(), ds.y.max()]
inter = 'auto'
c00 = ax[0,0].imshow(pse.PiD, interpolation= inter, origin='lower', extent=extent, cmap=cm)
c01 = ax[0,1].imshow(psi.PiD, interpolation= inter, origin='lower', extent=extent, cmap=cm)

c10 = ax[1,0].imshow(pse.ptheta, interpolation=inter, origin='lower', extent=extent, cmap=cm)
c11 = ax[1,1].imshow(psi.ptheta, interpolation=inter, origin='lower', extent=extent, cmap=cm)

# c00.set_clim(-1e-2, 1e-2)
# c01.set_clim(-5e-3, 5e-3)

# c10.set_clim(-5e-2, 5e-2)
# c11.set_clim(-5e-2, 5e-2)


c00.set_clim(-5e-2, 5e-2)
c01.set_clim(-1e-2, 1e-2)

c10.set_clim(-5e-1, 5e-1)
c11.set_clim(-5e-1, 5e-1)

formatter = ScalarFormatter(useMathText=True) # Renders as ×10⁻⁴ instead of 1e-4
formatter.set_scientific(True)
formatter.set_powerlimits((0, 0))

f.colorbar(c00, ax=ax[0,0], format=formatter)
f.colorbar(c01, ax=ax[0,1], format=formatter)
f.colorbar(c10, ax=ax[1,0], format=formatter)
f.colorbar(c11, ax=ax[1,1], format=formatter)

# %%
