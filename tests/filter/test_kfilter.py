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
ds = run.snapshot(0, variables=['bz'])
# ds_t = xr.open_dataset('~/turbOS/projects/scale_filter/data/149p6_rs.nc')
# ds = ds_t


# %%
from turbOS.analysis.spectra import energy_spectrum
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

fig, ax = plt.subplots()

Eb = energy_spectrum(ds.bz,
    method="parseval",
    remove_mean = True
)
print(Eb)

# ax.loglog(Eb.k, Eb, c = 'blue', ls = '--',label = rf'$B$')
# ax.tick_params(
#     axis="both",
#     which="both",
#     direction="in",
#     top=True,
#     right=True,
#     bottom=True,
#     left=True
# )