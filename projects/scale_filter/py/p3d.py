# %%
%load_ext autoreload
%autoreload 2


# %%
from turbOS.sim.p3d.p3d import P3D
import matplotlib.pyplot as plt

# %%
# vars = [
#     "ne", "jex", "jey", "jez",
#     "pexx", "pexy", "pexz", "peyy", "peyz", "pezz",
#     "ni", "jix", "jiy", "jiz",
#     "pixx", "pixy", "pixz", "piyy", "piyz", "pizz",
# ]

# run =p3d('/archive/tulasi/149p6_rs/', filenum='000')
# # run =p3d('/archive/tulasi/MEGARUNS_DATA_SUBSET/149p6', filenum = '000')
# # print(run.nx, run.ny, run.nz, run.data_type)
# raw = run.load_xarray(0, variables= vars)
# print(raw['jez'].dims)
# # print(raw)
# # print(raw.x.values[:5], raw.y.values[:5])
# # print(raw.attrs)

# %%
run = P3D(
    "/archive/tulasi/149p6_rs",
    filenum="000",
)

ds = run.load_xarray(
    0,
    variables=[
        "B",
        "ue",
        "Pe",
        "ne",
    ],
)
print(ds)

# %%
from turbOS.gradients.pderiv import vec_grad

grad_u = vec_grad(ds["ue"])
print(grad_u.dims)


# %%
from turbOS.moments.pressure import scalar_pressure, dev_P

Pi = dev_P(ds['Pe'])

print(Pi)
plt.imshow(Pi.sel(i='y', j='y'), cmap = 'bwr', origin='lower', extent=[ds.x.values[0], ds.x.values[-1], ds.y.values[0], ds.y.values[-1]])
plt.clim(-0.02, 0.02)
plt.colorbar()
plt.show()

# %%
from turbOS.gradients.pderiv import strain_tensor

D = strain_tensor(ds["ue"])
print(D.dims)

plt.imshow(D.sel(i='x', j='y'), cmap = 'bwr', origin='lower', extent=[ds.x.values[0], ds.x.values[-1], ds.y.values[0], ds.y.values[-1]])
plt.clim(-0.5, 0.5)
plt.colorbar()
plt.show()

# %%

from turbOS.pressure_strain import pressure_strain

PiDe = pressure_strain(
    ds['Pe'],
    ds['ue'],
)
print(PiDe['PiD'].dims) 

# %%
plt.imshow(PiDe['PiD'], cmap = 'bwr', origin='lower', extent=[ds.x.values[0], ds.x.values[-1], ds.y.values[0], ds.y.values[-1]])
plt.clim(-0.02, 0.02)
plt.colorbar()
plt.show()
v = 0.02
PiDe['PiD'].plot(cmap = 'bwr', vmin=-v, vmax=v, x = 'y', y = 'x')

# %%
print(ds['Pe'].dims)
print(ds['ue'].dims)

# %%


# %%



