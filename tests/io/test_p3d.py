# %%
from IPython import get_ipython
ipy = get_ipython()
if ipy is not None:
    ipy.run_line_magic('reload_ext', 'autoreload')
    ipy.run_line_magic('autoreload', '2')
# %%
import turbOS as tb

PATH = "/archive/tulasi/MEGARUNS_DATA_SUBSET/149p6"

run = tb.io.P3D(PATH)
ds = run.snapshot(0, variables=["Pe", "ue"])
# # %%
# from turbOS.analysis import pressure_strain
# ps = pressure_strain(ds.Pe, ds.ue)
