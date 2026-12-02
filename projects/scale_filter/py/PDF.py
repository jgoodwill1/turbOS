# %%
%load_ext autoreload
%autoreload 2

# %%
from turbOS.sim.p3d.p3d import P3D
import matplotlib.pyplot as plt
import numpy as np

# %%
import xarray as xr
run = P3D(
    "/archive/tulasi/MEGARUNS_DATA_SUBSET/149p6",
    filenum="000",
)
419
ds = run.load_xarray(419, variables=['Pe', 'ue', 'Pi', 'ui', 'J', 'Je', 'Ji', 'E', 'ne', 'ni'])
print(ds)
# ds = xr.open_dataset('../data/149p6_rs.nc')

# %%
# from turbos.filter import kfilter

# kfil = 13
# ds['Pe'] = kfilter(ds['Pe'], kfil)
# ds['ue'] = kfilter(ds['ne'] * ds['ue'], kfil)/ kfilter(ds['ne'], kfil)
# ds['Pi'] = kfilter(ds['Pi'], kfil)
# ds['ui'] = kfilter(ds['ni'] * ds['ui'], kfil)/ kfilter(ds['ni'], kfil)


# for name, da in ds.data_vars.items():

#     if {"x", "y"}.issubset(da.dims):
#         ds[name] = kfilter(
#             da,
#             kcut=13,
#         )

# %%
from turbOS.pressure_strain import pressure_strain
PSe = pressure_strain(ds['Pe'], ds['ue'])
ds['PiDe'], ds['pthe'] = PSe['PiD'], PSe['pth']

PSi = pressure_strain(ds['Pi'], ds['ui'])
ds['PiDi'], ds['pthi']  = PSi['PiD'], PSi['pth']


ds['JE'] = (ds["J"] * ds["E"]).sum("c")
ds['JeE'] = (ds["Je"] * ds["E"]).sum("c")
ds['JiE'] = (ds["Ji"] * ds["E"]).sum("c")

# %%
def standardize(da, dims=("x", "y")):
    mean = da.mean(dim=dims)
    std = da.std(dim=dims)

    return (da - mean) / std

# %%
pide_n = standardize(ds['PiDe'])
pidi_n = standardize(ds['PiDi'])
pthe_n = standardize(ds['pthe'])
pthi_n = standardize(ds['pthi'])
JE_n = standardize(ds['JE'])
JeE_n = standardize(ds['JeE'])
JiE_n = standardize(ds['JiE'])


# %%
print(pide_n)

# %%
# plt.hist(pide_n.values.flatten(), bins=6000, density = True, histtype = 'step')
# plt.xlim(-5, 5)
# plt.ylim(1e-6, 3)
# plt.yscale('log')

# %%
def gen_pdf(data, bins=2000):
    values = np.asarray(data).ravel()
    values = values[np.isfinite(values)& (values > -5) & (values < 5)]

    pdf, edges = np.histogram(values, bins=bins, density=True)
    centers = 0.5 * (edges[:-1] + edges[1:])

    # Empty bins cannot be displayed on a logarithmic axis.
    pdf[pdf == 0] = np.nan

    return centers, pdf

# %%
reg1 = [
    [-0.58, 0.43],
    [-0.43, 0.39],
    [-0.51, 0.51]
]

reg2 = [
    [-2.72, 2.58],
    [-2.88, 2.75],
    [-2.68, 2.66]
]

# %%
from scipy.stats import norm
x = np.linspace(-5, 5, 2000)
gaussian = norm.pdf(x, loc=0, scale=1)

pide_centers, pide_pdf = gen_pdf(pide_n.values)
pthi_centers, pthi_pdf = gen_pdf(pthi_n.values)
pidi_centers, pidi_pdf = gen_pdf(pidi_n.values)
pthe_centers, pthe_pdf = gen_pdf(pthe_n.values)
JE_centers, JE_pdf =     gen_pdf(JE_n.values)
JeE_centers, JeE_pdf =   gen_pdf(JeE_n.values)
JiE_centers, JiE_pdf =   gen_pdf(JiE_n.values)

pdfs = [pidi_pdf, pide_pdf, JE_pdf]
gaussians = [gaussian] * len(pdfs)

reg1 = []   
reg2 = []

# %%
import numpy as np

def find_regions(x, pdf, gaussian):
    diff = pdf - gaussian

    # Find crossing indices
    idx = np.where(diff[:-1] * diff[1:] < 0)[0]

    # Linear interpolation
    crosses = x[idx] - diff[idx] * (
        x[idx + 1] - x[idx]
    ) / (diff[idx + 1] - diff[idx])

    crosses = np.sort(crosses)

    # print(crosses)

    reg1 = [np.mean(crosses[(crosses < 0) & (crosses > -1)]), np.mean(crosses[(crosses > 0) & (crosses < 1)])]
    reg2 = [np.mean(crosses[(crosses < -1) & (crosses > -3)]), np.mean(crosses[(crosses > 1) & (crosses < 3)])]

    return reg1, reg2

# %%
reg1 = []
reg2 = []

for pdf, gaussian in zip(pdfs, gaussians):
    r1, r2 = find_regions(x, pdf, gaussian)
    reg1.append(r1)
    reg2.append(r2)

reg1 = np.array(reg1)
reg2 = np.array(reg2)

print(f"reg1 = {reg1.tolist()}")
print(f"reg2 = {reg2.tolist()}")

# %%
from scipy.stats import gaussian_kde, norm
import numpy as np




f, ax = plt.subplots(1, 3, figsize=(15, 5))
ax[0].plot(pthi_centers, pthi_pdf, color='green', label=r'$p\theta_i$', zorder=10)
ax[0].plot(pidi_centers, pidi_pdf, color='darkred', label=r'$Pi\text{-}D_i$', zorder=10)
ax[1].plot(pide_centers, pide_pdf, color='darkred', label=r'$Pi\text{-}D_e$', zorder=10)
ax[1].plot(pthe_centers, pthe_pdf, color='green', label=r'$p\theta_e$', zorder=10)
ax[2].plot(JE_centers, JE_pdf, color='darkred', label=r'$\mathbf{J}\cdot\mathbf{E}$', zorder=10)
ax[2].plot(JeE_centers, JeE_pdf, color='blue', label=r'$\mathbf{J}_e\cdot\mathbf{E}$', zorder=10)
ax[2].plot(JiE_centers, JiE_pdf, color='green', label=r'$\mathbf{J}_i\cdot\mathbf{E}$', zorder=10)




# reg1 = [[-0.58, 0.43], [-0.43, 0.39], [-0.51, 0.51]]
# reg2 = [[-2.72, 2.58], [-2.88, 2.75], [-2.68, 2.66]]


ax[0].axvspan(reg2[0][0], -5, color="lightpink", alpha=1, zorder=0)
ax[0].axvspan(reg2[0][1], 5,  color="lightpink", alpha=1, zorder=0)
ax[1].axvspan(reg2[1][0], -5, color="lightpink", alpha=1, zorder=0)
ax[1].axvspan(reg2[1][1], 5,  color="lightpink", alpha=1, zorder=0)
ax[2].axvspan(reg2[2][0], -5, color="lightpink", alpha=1, zorder=0)
ax[2].axvspan(reg2[2][1], 5,  color="lightpink", alpha=1, zorder=0)

ax[0].axvspan(reg2[0][0], reg2[0][1], fc="lightgray", alpha=1, zorder=1, ec='black', lw = 1)
ax[1].axvspan(reg2[1][0], reg2[1][1], fc="lightgray", alpha=1, zorder=1, ec='black', lw = 1)
ax[2].axvspan(reg2[2][0], reg2[2][1], fc="lightgray", alpha=1, zorder=1, ec='black', lw = 1)

ax[0].axvspan(reg1[0][0], reg1[0][1], fc="lightblue", alpha=1, zorder=2, ec='black', linewidth=1)
ax[1].axvspan(reg1[1][0], reg1[1][1], fc="lightblue", alpha=1, zorder=2, ec='black', linewidth=1)
ax[2].axvspan(reg1[2][0], reg1[2][1], fc="lightblue", alpha=1, zorder=2, ec='black', linewidth=1)


# nbins = 2000
# ax[0].hist(pidi_n.values.flatten(), bins=nbins, density=True, histtype='step', edgecolor = 'magenta', label=r'$Pi-D_i$')
# ax[0].hist(pthi_n.values.flatten(), bins=nbins, density=True, histtype='step', edgecolor = 'green')
# ax[1].hist(pide_n.values.flatten(), bins=nbins, density=True, histtype='step', edgecolor = 'magenta')
# ax[1].hist(pthe_n.values.flatten(), bins=nbins, density=True, histtype='step', edgecolor = 'green')
# ax[2].hist(JE_n.values.flatten()  , bins=nbins, density=True, histtype='step', edgecolor = 'magenta')
# ax[2].hist(JeE_n.values.flatten(), bins=nbins, density=True, histtype='step', edgecolor = 'blue')
# ax[2].hist(JiE_n.values.flatten(), bins=nbins, density=True, histtype='step', edgecolor = 'green')


for a in ax:
    a.set_yscale('log')
    a.set_ylim(1e-6, 2e0)
    a.set_xlim(-5, 5)
    a.set_box_aspect(1) 

    a.plot(
        x,
        gaussian,
        "--",
        color='black',
        label="Gaussian",
        zorder=3
    )

    a.tick_params(
        axis='both',          # Apply to both X and Y axes
        which='both',         # Apply to both major and minor ticks (critical for log scale)
        direction='in',       # Put ticks inside the plot
        top=True,             # Draw ticks on the top edge
        right=True,           # Draw ticks on the right edge
        bottom=True,          # Draw ticks on the bottom edge
        left=True             # Draw ticks on the left edge
    )

    a.legend(loc = 'lower center', fontsize = 14, framealpha = 1)

for a, label in zip(ax, ['(a)', '(b)', '(c)']):
    a.text(
        0.05, 0.95, label,
        transform=a.transAxes,
        ha='left', va='top',
        fontsize=14,
        fontweight='bold',
    )
reg_labels = [r'$\mathrm{I}$', r'$\mathrm{II}$', r'$\mathrm{III}$']

for a in ax:
    a.text(
        0.5, 0.35, reg_labels[0],
        transform=a.transAxes,
        ha='center', va='center',
        fontsize=16,
        fontweight='bold',
    )

for a in ax:
    a.text(
        0.35, 0.35, reg_labels[1],
        transform=a.transAxes,
        ha='center', va='center',
        fontsize=16,
        fontweight='bold',
    )
    a.text(
        0.65, 0.35, reg_labels[1],
        transform=a.transAxes,
        ha='center', va='center',
        fontsize=16,
        fontweight='bold',
    )

for a in ax:
    a.text(
        0.15, 0.35, reg_labels[2],
        transform=a.transAxes,
        ha='center', va='center',
        fontsize=16,
        fontweight='bold',
    )
    a.text(
        0.85, 0.35, reg_labels[2],
        transform=a.transAxes,
        ha='center', va='center',
        fontsize=16,
        fontweight='bold',
    )

    a.tick_params(axis='both', labelsize=15)
plt.tight_layout()
f.savefig('../fig/PDF.png')

# %%


# %%
from turbOS.statistics import kurtosis

pthi_kurt = kurtosis(pthi_n)
pidi_kurt = kurtosis(pidi_n)

pthe_kurt = kurtosis(pthe_n)
pide_kurt = kurtosis(pide_n)

je_kurt = kurtosis(JE_n)

# %%
print(pthi_kurt.values, pidi_kurt.values, '\n', pthe_kurt.values, pide_kurt.values, '\n',je_kurt.values)

# %%
means = ds.mean()
stds = ds.std()

# %%
print(f'''pthi = {means['pthi'].values:.2e}, {stds['pthi'].values:.2e}, {pthi_kurt.values:.3f} \n
pidi = {means['PiDi'].values:.2e}, {stds['PiDi'].values:.2e}, {pidi_kurt.values:.3f}\n
pthe = {means['pthe'].values:.2e}, {stds['pthe'].values:.2e}, {pthe_kurt.values:.3f}\n
pide = {means['PiDe'].values:.2e}, {stds['PiDe'].values:.2e}, {pide_kurt.values:.3f}\n
je =   {means['JE'].values:.2e}, {stds['JE'].values:.2e}, {je_kurt.values:.3f}\n
''')


