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
# ds = run.load_xarray(419, variables=['J', 'Ji', 'Je', 'E', 'ne', 'ni'])
# print(ds)
ds = xr.open_dataset('../data/149p6_rs.nc')
print(ds.keys())

# %%
# from turbOS.filter import kfilter
# kf = 20

# ds['Ji'] = kfilter(ds['Ji'], kf)
# ds['Je'] = kfilter(ds['Je'], kf)
# ds['ne'] = kfilter(ds['ne'], kf)
# ds['ni'] = kfilter(ds['ni'], kf)
# ds['E']  = kfilter(ds['E'] , kf)

# %%
from scipy.ndimage import uniform_filter, gaussian_filter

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

import numpy as np
import xarray as xr
import json

dx = (ds.x[1] - ds.x[0]).values
dy = (ds.y[1] - ds.y[0]).values

n = 20
ells = np.logspace(np.log10(5e-2), np.log10(70), num=n)

l_filter = {
    "Pi_bb": [],
    "Pi_bb_i": [],
    "Pi_bb_e": [],
    # "JE_resolved": [],
    # "JeE_resolved": [],
    # "JiE_resolved": [],
    "Lambda_ub": [],
    "Lambda_ub_e": [],
    "Lambda_ub_i": [],
}

for num, ell in enumerate(ells):
    print(num, ell)

    # Filter species densities
    ni_bar = coarse_grain(ds["ni"], ell, dx, dy, kind="boxcar")
    ne_bar = coarse_grain(ds["ne"], ell, dx, dy, kind="boxcar")

    # Initialize filtered vector fields
    Ji_bar = xr.zeros_like(ds["Ji"])
    Je_bar = xr.zeros_like(ds["Je"])
    E_bar = xr.zeros_like(ds["E"])

    Ei_sgs = xr.zeros_like(ds["E"])
    Ee_sgs = xr.zeros_like(ds["E"])

    for i in range(3):

        comp = ds["E"].c.values[i]

        # Filter current densities
        ji_bar = coarse_grain(
            ds["Ji"].isel(c=i),
            ell, dx, dy, kind="boxcar"
        )

        je_bar = coarse_grain(
            ds["Je"].isel(c=i),
            ell, dx, dy, kind="boxcar"
        )

        # Filter electric field
        e_bar = coarse_grain(
            ds["E"].isel(c=i),
            ell, dx, dy, kind="boxcar"
        )

        # Favre-filtered electric fields
        ei_tilde = coarse_grain(
            ds["ni"] * ds["E"].isel(c=i),
            ell, dx, dy, kind="boxcar"
        ) / ni_bar

        ee_tilde = coarse_grain(
            ds["ne"] * ds["E"].isel(c=i),
            ell, dx, dy, kind="boxcar"
        ) / ne_bar

        # Save filtered components
        Ji_bar.loc[{"c": comp}] = ji_bar
        Je_bar.loc[{"c": comp}] = je_bar
        E_bar.loc[{"c": comp}] = e_bar

        # SGS electric-field corrections
        Ei_sgs.loc[{"c": comp}] = ei_tilde - e_bar
        Ee_sgs.loc[{"c": comp}] = ee_tilde - e_bar

    # Species electromagnetic SGS flux
    Pi_bb_i = -(Ji_bar * Ei_sgs).sum("c")
    Pi_bb_e = -(Je_bar * Ee_sgs).sum("c")

    # Total SGS flux
    Pi_bb = Pi_bb_i + Pi_bb_e

    # Resolved electric work
    J_bar = Ji_bar + Je_bar
    JE_resolved = (J_bar * E_bar).sum("c")
    JeE_resolved = (Je_bar * E_bar).sum("c")
    JiE_resolved = (Ji_bar * E_bar).sum("c")

    # Yang's filtered electromagnetic-bulk-flow exchange
    Lambda_ub = Pi_bb - JE_resolved
    Lambda_ub_e = Pi_bb_e - JeE_resolved
    Lambda_ub_i = Pi_bb_i - JiE_resolved

    # Spatial averages
    l_filter["Pi_bb"].append(
        float(Pi_bb.mean(("x", "y")).values)
    )
    l_filter["Pi_bb_i"].append(
        float(Pi_bb_i.mean(("x", "y")).values)
    )
    l_filter["Pi_bb_e"].append(
        float(Pi_bb_e.mean(("x", "y")).values)
    )
    # l_filter["JE_resolved"].append(
    #     float(JE_resolved.mean(("x", "y")).values)
    # )
    # l_filter["JeE_resolved"].append(
    #     float(JeE_resolved.mean(("x", "y")).values)
    # )    
    # l_filter["JiE_resolved"].append(
    #     float(JiE_resolved.mean(("x", "y")).values)
    # )
    l_filter["Lambda_ub_e"].append(
        float(Lambda_ub_e.mean(("x", "y")).values)
    )
    l_filter["Lambda_ub_i"].append(
        float(Lambda_ub_i.mean(("x", "y")).values)
    )
    l_filter["Lambda_ub"].append(
        float(Lambda_ub.mean(("x", "y")).values)
    )

# Save results
json_output = json.dumps(l_filter, indent=4)
print(json_output)

with open("../data/l_filter_SGS_JE.json", "w") as f:
    f.write(json_output)


# %%
fig, ax = plt.subplots(figsize=(8, 8), layout = 'constrained')
plt.rcParams.update({'font.size': 20})
ax.ticklabel_format(axis="both", style="sci", scilimits=(0, 0), useMathText=True)

n = 20
ax.semilogx(ells, l_filter['Pi_bb'] , marker = 's', color='tab:blue', lw=2, label=r'$\langle \Pi^{\mathrm{b b})}\rangle$')
ax.semilogx(ells, l_filter['Pi_bb_i'], marker = 's', color='tab:orange', lw=2, label=r'$\langle \Pi_{e}^{\mathrm{b b}}\rangle$')
ax.semilogx(ells, l_filter['Pi_bb_e'], marker = 's', color='tab:green', lw=2, label=r'$\langle \Pi_{i}^{\mathrm{b b}}\rangle$')
ax.axhline(0, ls = '--', c = 'black')
# ax.set_ylim(-1e-5, 9e-5)
ax.set_xlim(5e-2, 70)

ax.legend(loc = 'upper left')



fig.savefig('../fig/SF_Pi.png', dpi = 300)

# %%
fig, ax = plt.subplots(figsize=(8, 8), layout = 'constrained')
plt.rcParams.update({'font.size': 20})
ax.ticklabel_format(axis="both", style="sci", scilimits=(0, 0), useMathText=True)

n = 20
# ax.semilogx(ells, l_filter['JE_resolved'] , marker = 's', color='tab:blue', lw=2, label=r'$\langle \Pi^{\mathrm{b b})}\rangle$')
ax.semilogx(ells, l_filter['Lambda_ub'], marker = 's', color='tab:green', lw=2, label=r'$\langle \Lambda^{\mathrm{u b}}\rangle$')
ax.semilogx(ells, l_filter['Lambda_ub_e'], marker = 's', color='tab:orange', lw=2, label=r'$\langle \Lambda_{e}^{\mathrm{u b}}\rangle$')
ax.semilogx(ells, l_filter['Lambda_ub_i'], marker = 's', color='tab:blue', lw=2, label=r'$\langle \Lambda_{i}^{\mathrm{u b}}\rangle$')
ax.axhline(0, ls = '--', c = 'black')
# ax.set_ylim(-1e-5, 9e-5)
ax.set_xlim(5e-2, 70)

ax.legend(loc = 'upper left')



fig.savefig('../fig/SF_Lambda.png', dpi = 300)





