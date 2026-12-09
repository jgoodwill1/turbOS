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

from turbOS.analysis.spectra import energy_spectrum
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

fig, ax = plt.subplots()

Eb = energy_spectrum(ds.B,
    method="parseval",
    remove_mean = True,
    density = True
)

ax.loglog(Eb.k, Eb, c = 'blue', ls = '--',label = rf'$B$')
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