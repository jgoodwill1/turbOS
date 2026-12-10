import numpy as np
import xarray as xr
from turbOS.analysis.spectra import energy_spectrum
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# x = np.linspace(0, 2 * np.pi, 32, endpoint=False)
# wave = xr.DataArray(np.sin(x), dims="x", coords={"x": x})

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
ds = run.snapshot(45, variables=['B'])
# ds_t = xr.open_dataset('~/turbOS/projects/scale_filter/data/149p6_rs.nc')
# ds['bz'] = ds_t.B.sel(c = 'z')
# ds = ds_t.B


# %%
from turbOS.analysis.spectra import energy_spectrum
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

fig, ax = plt.subplots()

from turbOS.analysis.spectra import energy_spectrum

E2_bz = energy_spectrum(ds.B)

dbz2 = ds.B - ds.B.mean(("x", "y"), skipna=False)
e2_real = 0.5 * (abs(dbz2) ** 2).mean(("x", "y"), skipna=False)
e2_fft = (1/2) * np.sum(E2_bz) * (E2_bz.dk)

ax.loglog(E2_bz.k, E2_bz, c = 'red', ls = '--',label = rf'$B_Z$')
p0 = {
    'xlim': (5e-2, 1e2),
    'ylim': (1e-9, 1e0)
    }

ax.set(**p0)
ax.tick_params(
    axis="both",
    which="both",
    direction="in",
    top=True,
    right=True,
    bottom=True,
    left=True
)