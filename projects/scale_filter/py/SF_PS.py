# %%
%reload_ext autoreload
%autoreload 2

from turbOS.sim.p3d.p3d import P3D
import matplotlib.pyplot as plt
import xarray as xr
import numpy as np

run = P3D(
    "/archive/tulasi/MEGARUNS_DATA_SUBSET/149p6",
    filenum="000",
)
# #419
# ds = run.load_xarray(419, variables=['Pe', 'ue', 'Pi', 'ui', 'ne', 'ni', 'E'])
# print(ds)
ds = xr.open_dataset('../data/149p6_rs.nc')

# %%
from turbOS.filter import kfilter
kf = 150

ds['Pe'] = kfilter(ds['Pe'], kf)
ds['ue'] = kfilter(ds['ue'], kf)
ds['Pi'] = kfilter(ds['Pi'], kf)
ds['ui'] = kfilter(ds['ui'], kf)

# %%
print(len(ds.x))

# %%
from turbOS.pressure_strain import pressure_strain
PSe = pressure_strain(ds['Pe'], ds['ue'])
ds['PiDe'], ds['pthe'] = PSe['PiD'], PSe['pth']

PSi = pressure_strain(ds['Pi'], ds['ui'])
ds['PiDi'], ds['pthi']  = PSi['PiD'], PSi['pth']
ds['JE'] = (ds["J"] * ds["E"]).sum("c")

# %%
from scipy.ndimage import uniform_filter, gaussian_filter

def boxcar_filter(field, ell, dx, dy):
    nx = max(1, round(ell / dx))
    ny = max(1, round(ell / dy))

    nx += (nx % 2 == 0)
    ny += (ny % 2 == 0)

    return uniform_filter(
        field,
        size=(len(ds.x.values), len(ds.y.values)),
        mode="wrap"
    )

# %%
def coarse_grain(field, ell, dx, dy, kind='boxcar'):
    """Centered 2D filter with periodic boundary conditions.

    For boxcar, ell is the approximate filter width in both x and y.
    For Gaussian, ell is sigma in each spatial direction (one convention).
    """
    if ell == 0:
        return field
    if kind == 'boxcar':
        def odd_width(width):
            n = max(1, int(round(width)))
            return n if n % 2 else n + 1
        widths = (odd_width(ell / dx), odd_width(ell / dy))
        return uniform_filter(field, size=widths, mode='wrap')
    elif kind == 'gaussian':
        return gaussian_filter(field, sigma=(ell / dx, ell / dy),
                               mode='wrap', truncate=4.0)
    else:
        raise ValueError("kind must be 'boxcar' or 'gaussian'")

# %%
ns = np.logspace(0, 1, num=10)

# %%
# dx = (ds.x[1] - ds.x[0]).values
# dy = (ds.y[1] - ds.y[0]).values


# n = 30
# for species in ['e', 'i']:
#     print(species)
#     # ns = np.logspace(np.log10(0.05), np.log10(70), num=n)
#     # ells = ns * dx
#     ells = np.logspace(np.log10(5e-2), np.log10(70), num=n)
#     # print(ells)
#     num = 0
#     l_filter = {'ptheta': [], 'PiD': [], 'total': []}
#     for ell in np.asarray(ells):
#         print(num, ell)
#         num += 1
#         Pe_bar = xr.apply_ufunc(
#             coarse_grain,
#             ds[f'P{species}'],
#             input_core_dims=[["x", "y"]],
#             output_core_dims=[["x", "y"]],
#             kwargs={"ell": ell, "dx": dx, "dy": dy, "kind": "boxcar"},
#             vectorize=True,
#         )

#         ne_bar = coarse_grain(ds[f'n{species}'], ell, dx, dy, kind="boxcar")

#         ue_tilde = ds[f'u{species}'].copy()

#         for i in range(3):
#             nue_bar = coarse_grain(
#                 ds[f'n{species}'] * ds[f'u{species}'].isel(c=i),
#                 ell,
#                 dx,
#                 dy,
#                 kind="boxcar"
#             )

#             ue_tilde.loc[{"c": ds[f'u{species}'].c.values[i]}] = nue_bar / ne_bar


#         PS = pressure_strain(Pe_bar, ue_tilde)
#         l_filter['ptheta'].append(np.mean(PS['pth'].values))
#         l_filter['PiD'].append(np.mean(PS['PiD'].values))
#         l_filter['total'].append(np.mean((PS['pth'] + PS['PiD']).values))

#     import json

#     json_output = json.dumps(l_filter, indent=4, )
#     print(json_output)

#     with open(f"../data/l_filter({species}).json", "w") as f:
#         f.write(json_output)


# %%
n = 30
ells = np.logspace(np.log10(5e-2), np.log10(70), num=n)

# %%
print(ells)

# %%
import json

with open("../data/l_filter(i).json", "r", encoding="utf-8") as file:
    li_filter = json.load(file)

with open("../data/l_filter(e).json", "r", encoding="utf-8") as file:
    l_filter = json.load(file)


total = {'ptheta': [], 'PiD': [], 'total': []}

total['ptheta'] = np.array(li_filter['ptheta']) + np.array(l_filter['ptheta'])
total['PiD'] = np.array(li_filter['PiD']) + np.array(l_filter['PiD'])
total['total'] =  np.array(li_filter['PiD']) + np.array(li_filter['ptheta']) + np.array(l_filter['PiD']) + np.array(l_filter['ptheta'])

# %%
print(total['total'])

# %%
fig, ax = plt.subplots(1, 3, figsize=(20, 5), layout = 'constrained')
plt.rcParams.update({'font.size': 20})
for a in ax.ravel():
    a.ticklabel_format(axis="both", style="sci", scilimits=(0, 0), useMathText=True)
n = 30
ells = np.logspace(np.log10(5e-2), np.log10(70), num=n)
ax[0].semilogx(ells, li_filter['PiD'],    marker = 's', c='tab:blue', lw=2, label=r'$\langle \Phi_{i,\ell}^{\mathrm{Pi\text{-}D}}\rangle$')
ax[0].semilogx(ells, li_filter['ptheta'], marker = 's', c='tab:orange', lw=2, label = r'$\langle \Phi_{i,\ell}^{\mathrm{p \theta}}\rangle$')
ax[0].semilogx(ells, li_filter['total'],  marker = 's', c = 'green', label = r'$\langle \Phi_{i,\ell}^{uT} \rangle$')
ax[0].axhline(0, ls = '--', c = 'black')
ax[0].set_ylim(-1e-5, 9e-5)
ax[0].set_xlim(5e-2, 70)
ax[0].set_title('(a) Ions')


ax[1].semilogx(ells, l_filter['PiD'],    marker = 's', c='tab:blue', lw=2, label=r'$\langle \Phi_{e,\ell}^{\mathrm{Pi\text{-}D}}\rangle$')
ax[1].semilogx(ells, l_filter['ptheta'], marker = 's', c='tab:orange', lw=2, label = r'$\langle \Phi_{e,\ell}^{\mathrm{p \theta}}\rangle$')
ax[1].semilogx(ells, l_filter['total'],  marker = 's', c = 'green', label = r'$\langle \Phi_{e,\ell}^{\mathrm{uT}}\rangle$')
ax[1].axhline(0, ls = '--', c = 'black')
ax[1].set_ylim(-1e-5, 9e-5)
ax[1].set_xlim(5e-2, 70)
ax[1].set_title('(b) Electrons')

ax[2].semilogx(ells, total['PiD'],    marker = 's', c='tab:blue', lw=2, label=r'$\langle \Phi_\ell^{\mathrm{Pi\text{-}D}}\rangle$')
ax[2].semilogx(ells, total['ptheta'], marker = 's', c='tab:orange', lw=2, label = r'$\langle \Phi_\ell^{p \theta}\rangle$')
ax[2].semilogx(ells, total['total'],  marker = 's', c = 'green', label = r'$\langle \Phi_{\ell}^{uT} \rangle$')
ax[2].axhline(0, ls = '--', c = 'black')
ax[2].set_ylim(-1e-5, 18e-5)
ax[2].set_xlim(5e-2, 70)
ax[2].set_title('(c) Total')

ax[0].legend()
ax[1].legend()
ax[2].legend()

ax[0].set_xlabel(r'$\ell/d_i$')
ax[1].set_xlabel(r'$\ell/d_i$')
ax[2].set_xlabel(r'$\ell/d_i$')



fig.savefig('../fig/SF_PS.png', dpi = 300)

# %%



