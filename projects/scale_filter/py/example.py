# %%
%load_ext autoreload
%autoreload 2
import turbOS.io as io 
# %%
from turbOS.sim.p3d.p3d import P3D
import matplotlib.pyplot as plt

# %%
run = P3D(
    "/archive/tulasi/149p6_rs",
    filenum="000",
)

ds = run.snapshot(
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

from turbOS.pressure_strain import pressure_strain

PiDe = pressure_strain(
    ds.Pe,
    ds.ue,
)
print(PiDe['PiD'].dims) 

# %%
plt.imshow(PiDe['PiD'], cmap = 'bwr', origin='lower', extent=[ds.x.values[0], ds.x.values[-1], ds.y.values[0], ds.y.values[-1]])
plt.clim(-0.02, 0.02)
plt.colorbar()
# %%
