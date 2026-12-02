# %%
%load_ext autoreload
%autoreload 2

# %%
from turbOS.io.p3d import P3D
import matplotlib.pyplot as plt

# %%
import xarray as xr
# run = P3D(
#     "/archive/tulasi/MEGARUNS_DATA_SUBSET/149p6",
#     filenum="000",
# )
# #419
# ds = run.snapshot(419, variables=['Pe', 'ue', 'Pi', 'ui', 'J'])
# print(ds)
ds = xr.open_dataset('../projects/scale_filter/data/149p6_rs.nc')

# %%
f, ax = plt.subplots(1,1, sharey= True)
vm = 1.5

jz = ds['J'].sel(c = 'z').transpose()
c0 = ax.pcolormesh(jz, cmap= 'bwr', vmin = -vm, vmax = vm)

plt.tight_layout()
plt.show()

# %%
# from turbOS.filter import kfilter
# ds['Pe'] = kfilter(ds['Pe'], 13)
# ds['ue'] = kfilter(ds['ue'], 13)
# ds['Pi'] = kfilter(ds['Pi'], 13)
# ds['ui'] = kfilter(ds['ui'], 13)

# %%
from turbOS.diagnostics.pressure_strain import pressure_strain

ds['PiDe'] = pressure_strain(ds['Pe'], ds['ue'])['PiD']
ds['PiDi'] = pressure_strain(ds['Pi'], ds['ui'])['PiD']


# %%
import numpy as np

print('Pide=', np.mean(ds['PiDe'].values))
print('Pidi=', np.mean(ds['PiDi'].values))

# %%
f, ax = plt.subplots(1,2, sharey= True)

thr1 = 1e-3
thr2 = 5e-4

cmap = plt.colormaps["viridis"].with_extremes(under="white", over="red")


pide_thr = ds["PiDe"].where(
    np.abs(ds["PiDe"]) > thr1
)


pidi_thr = ds["PiDi"].where(
    np.abs(ds["PiDi"]) > thr2
)

xx = ds["x"].values
c0 = ax[0].pcolormesh(xx, xx, pide_thr, cmap= cmap, vmin = thr1)
# c0.set_clim(-0.005, 0.005)
# ax[0].set_box_aspect(1)

c1 = ax[1].pcolormesh(xx, xx, pidi_thr, cmap= cmap, vmin = thr2)
# c1.set_clim(-0.005, 0.005)
# f.colorbar(c1, ax=ax[1])
# ax[1].set_box_aspect(1)
for a in ax:
    a.set_aspect('equal')
plt.tight_layout()
plt.show()


