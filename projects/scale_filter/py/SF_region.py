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
#22 for twci = 102
vars = ['J', 'Je','Ji','E', 'Pe', 'ue', 'Pi', 'ui', 'ne']
ds = run.load_xarray(45, variables=vars)
# run_rs = xr.open_dataset('../data/149p6_rs.nc')
# ds_t = run_rs[vars]
# ds_t.attrs = ds.attrs.copy()
# ds = ds_t



# %%
from turbOS.analysis.energy_transfer import pressure_strain
PSe = pressure_strain(ds['Pe'], ds['ue'])
PSi = pressure_strain(ds['Pi'], ds['ui'])
for name in PSe.data_vars:
    PSe[name].attrs = ds.attrs.copy()
    PSi[name].attrs = ds.attrs.copy()

ds['JE'] = (ds["J"] * ds["E"]).sum("c")
ds['JeE'] = (ds["Je"] * ds["E"]).sum("c")
ds['JiE'] = (ds["Ji"] * ds["E"]).sum("c")

# %%
def standardize(da, dims=("x", "y")):
    mean = da.mean(dim=dims)
    std = da.std(dim=dims)

    return (da - mean) / std

# %%
pide_n = standardize(PSe.PiD)
pidi_n = standardize(PSi.PiD)
pthe_n = standardize(PSe.ptheta)
pthi_n = standardize(PSi.ptheta)
JE_n = standardize(ds['JE'])
JeE_n = standardize(ds['JeE'])
JiE_n = standardize(ds['JiE'])

# %%
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

cmap1 = ListedColormap(['lightblue'])
cmap1.set_bad('white')

cmap2 = ListedColormap(['lightgray'])
cmap2.set_bad('white')

cmap3 = ListedColormap(['red'])
cmap3.set_bad('white')

cmaps = [cmap1, cmap2, cmap3]

variables = [pthi_n, pidi_n, JE_n]

reg1 = [[-0.5405667715207397, 0.5140992959613514], [-0.48764179010381503, 0.478591183111319], [-0.5086357399012262, 0.49288573715973943]]
reg2 = [[-2.5103632119851267, 2.45542483831084], [-2.553627682540897, 2.551988071462952], [-2.5241180393181706, 2.514248337098612]]
masks = {}
masked_data = {}

for col, data in enumerate(variables):
    lo1, hi1 = reg1[col]
    lo2, hi2 = reg2[col]

    valid = np.isfinite(data)

    masks[0, col] = valid & (data >= lo1) & (data <= hi1)

    masks[1, col] = valid & (
        ((data >= lo2) & (data < lo1)) |
        ((data > hi1) & (data <= hi2))
    )

    masks[2, col] = valid & ((data < lo2) | (data > hi2))

    for row in range(3):
        masked_data[row, col] = data.where(masks[row, col])

# %%
ds.x[0].dtype

# %%
fig, ax = plt.subplots(3, 3, figsize=(12, 12), sharex=True, sharey=True)

for row in range(3):
    for col in range(3):
        ax[row, col].set_box_aspect(1) 
        ext = (ds.x[0], ds.x[-1], ds.y[0], ds.y[-1])
        ax[row, col].imshow(masked_data[row, col], interpolation='bicubic', extent = ext, origin = 'lower', cmap=cmaps[row])

        # masked_data[row, col].plot(
        #     ax=ax[row, col],
        #     cmap=cmap,
        #     vmin=0, vmax=1,
        #     add_colorbar=False,
        # )

        # ax[row, col].text(
        #     0.05, 0.95, f'({chr(97 + row * 3 + col)})',
        #     transform=ax[row, col].transAxes,
        #     ha='left', va='top',
        #     fontsize=14,
        # )

        for i, region in enumerate(["Region I", "Region II", "Region III"]):
            ax[i, -1].text(
                1.05, 0.5, region,
                transform=ax[i, -1].transAxes,
                rotation=90,
                va="center",
                ha="left",
                fontsize=14
            )

        ax[row, 0].set_ylabel(r'$y (d_i)$' , fontsize = 14)
        ax[-1, col].set_xlabel(r'$x (d_i)$', fontsize = 14)

txt = ['(a)', '(b)', '(c)', '(d)', '(e)', '(f)', '(g)', '(h)', '(i)']
for i, axs in enumerate(ax.flatten()):
    axs.text(
        0.05, 0.95, txt[i],
        transform=axs.transAxes,
        ha='left', va='top',
        fontsize=14,
    )



ax[0, 0].set_title(r'$p \theta_i$', fontsize=16)
ax[0, 1].set_title(r'$Pi\text{-}D_i$', fontsize=16)
ax[0, 2].set_title(r'$j \cdot E$', fontsize=16)

plt.tight_layout()
fig.savefig('../fig/SF_region.png')

# %%



