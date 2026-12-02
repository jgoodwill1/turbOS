# %%
%reload_ext autoreload
%autoreload 2

# %%
from turbOS.sim.p3d.p3d import P3D
import matplotlib.pyplot as plt
import xarray as xr
import numpy as np

# %%
# run = P3D(
#     "/archive/tulasi/MEGARUNS_DATA_SUBSET/149p6",
#     filenum="000",
# )
# #419
# ds = run.load_xarray(419, variables=['Pe', 'ue', 'Pi', 'ui', 'ne', 'ni', 'E', 'J', 'Je', 'Ji'])
# print(ds)
ds = xr.open_dataset('../data/149p6_rs.nc')

# %%
from turbOS.filter import kfilter
# kf = None
kf = 100

ds['Pe'] = kfilter(ds['Pe'], kf)
ds['ue'] = kfilter(ds['ue'], kf)
ds['Pi'] = kfilter(ds['Pi'], kf)
ds['ui'] = kfilter(ds['ui'], kf)

for name, da in ds.data_vars.items():

    if {"x", "y"}.issubset(da.dims):
        ds[name] = kfilter(
            da,
            kcut=kf,
        )

# %%
from turbOS.pressure_strain import pressure_strain
PSe = pressure_strain(ds['Pe'], ds['ue'])
ds['PiDe'], ds['pthe'] = PSe['PiD'], PSe['pth']

PSi = pressure_strain(ds['Pi'], ds['ui'])
ds['PiDi'], ds['pthi']  = PSi['PiD'], PSi['pth']
ds['JE'] = (ds["J"] * ds["E"]).sum("c")
# ds['JeE'] = (ds["Je"] * ds["E"]).sum("c")
# ds['JiE'] = (ds["Ji"] * ds["E"]).sum("c")

# %%
# from turbOS.statistics import increment_kurtosis
# import xarray as xr
# import numpy as np

# max_shift = min(ds['PiDe'].sizes["x"], ds['PiDe'].sizes["y"]) // 2
# shifts = np.unique(
#     np.rint(np.geomspace(1, max_shift, 60)).astype(int)
# )

# K_e = xr.Dataset({
#     "PiD_x": increment_kurtosis(ds['PiDe'], "x", shifts),
#     "PiD_y": increment_kurtosis(ds['PiDe'], "y", shifts),
#     "ptheta_x": increment_kurtosis(ds['pthe'], "x", shifts),
#     "ptheta_y": increment_kurtosis(ds['pthe'], "y", shifts),
# })

# from turbOS.statistics import increment_kurtosis


# max_shift = min(ds['PiDi'].sizes["x"], ds['PiDi'].sizes["y"]) // 2
# shifts = np.unique(
#     np.rint(np.geomspace(1, max_shift, 60)).astype(int)
# )

# K_i = xr.Dataset({
#     "PiD_x": increment_kurtosis(ds['PiDi'], "x", shifts),
#     "PiD_y": increment_kurtosis(ds['PiDi'], "y", shifts),
#     "ptheta_x": increment_kurtosis(ds['pthi'], "x", shifts),
#     "ptheta_y": increment_kurtosis(ds['pthi'], "y", shifts),
# })

# import xarray as xr

# K = xr.concat(
#     [K_e, K_i],
#     dim=xr.IndexVariable("species", ["electron", "ion"]),
#     join="exact",
# )
# if kf == None:
#     kf = 0
# K.to_netcdf(f"../data/inc_k{kf}_t.nc")

# %%
kf = 100
K = xr.load_dataset(f"../data/inc_k{kf}_t.nc")

K_e = K.sel(species="electron", drop=True)
K_i = K.sel(species="ion", drop=True)

# %%
print(K_e['ptheta_x'].values)

# %%
fig, ax = plt.subplots(2,2, figsize = (12, 8))

ax[0,1].set_title("Electron")
ax[0,0].set_title("Ion")


ax[0,1].plot(K_e.ell, K_e.ptheta_x, ls = '-', c = 'red', label= r"$\kappa_{x}(p \theta_e)$")
ax[0,1].plot(K_e.ell, K_e.ptheta_y, ls = '--', c = 'red', label=r"$\kappa_{y}(p \theta_e)$")

ax[0,0].plot(K_i.ell, K_i.ptheta_x, ls = '-', c = 'blue', label= r"$\kappa_{x}(p \theta_i)$")
ax[0,0].plot(K_i.ell, K_i.ptheta_y, ls = '--', c = 'blue', label=r"$\kappa_{y}(p \theta_i)$")

ax[1,1].plot(K_e.ell, K_e.PiD_x, ls = '-', c = 'red', label= r"$\kappa_{x}( Pi\text{-}D_e)$")
ax[1,1].plot(K_e.ell, K_e.PiD_y, ls = '--', c = 'red', label=r"$\kappa_{y}( Pi\text{-}D_e)$")

ax[1,0].plot(K_i.ell, K_i.PiD_x, ls = '-', c = 'blue', label= r"$\kappa_{x}(Pi\text{-}D_i)$")
ax[1,0].plot(K_i.ell, K_i.PiD_y, ls = '--', c = 'blue', label=r"$\kappa_{y}(Pi\text{-}D_i)$")


# ax[0,0].set_ylim(0, 10)
# ax[0,1].set_ylim(0, 10)

# ax[1,0].set_ylim(0, 30)
# ax[1,1].set_ylim(0, 200)


for i in range(2):
    for j in range(2):
        ax[i,j].grid(True)


for i in range(2):
        ax[0,i].axhline(3, color="k", linestyle="--")
        ax[0,i].set(xscale="log", xlabel=r"$\ell/d_i$")
        ax[0,i].set_ylim(0, 5)
        ax[0,i].set_xlim(4e-2, 7e1)
        ax[0,i].legend()

for i in range(2):
        ax[1,i].axhline(3, color="k", linestyle="--")
        ax[1,i].set(xscale="log", xlabel=r"$\ell/d_i$")
        ax[1,i].set_xlim(4e-2, 7e1)
        ax[1,i].legend(loc='upper right')
fig.tight_layout()
fig.savefig("../fig/SD_kurtosis.png")

# %%
from turbOS.statistics import kurtosis

pthi_kurt = kurtosis(ds['pthi'])
pidi_kurt = kurtosis(ds['PiDi'])

pthe_kurt = kurtosis(ds['pthe'])
pide_kurt = kurtosis(ds['PiDe'])

je_kurt = kurtosis(ds['JE'])

# %%
print(pthi_kurt.values, pidi_kurt.values, '\n', pthe_kurt.values, pide_kurt.values, '\n',je_kurt.values)


