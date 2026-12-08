# %%

import numpy as np
import numpy.fft as nf

# def PerpSpectrum(ar,sumax=2,lenx=2*np.pi,leny=2*np.pi,lenz=2*np.pi):
#    """
#       PerpSpectrum(ar,sumax=2,lenx=2*pi,leny=2*pi,lenz=2*pi)
#       ar -> Array to compute the spectrum
#       sumax -> Axis of magnetic field direction. Right now only x,y,z = 0,1,2
#       lenx,leny,lenz -> System size in x,y,z directions to take into
#                         account the anisotropy of system if any

#       RETURNS:
#       kk -> Wavenumber array
#       fekp -> Spectrum of the array
#    """
#    if len(ar) == 0:
#       print('No array provided! Exiting!')
#       return
#    ar=ar-np.mean(ar)
#    nx=np.shape(ar)[0];kx=nf.fftshift(nf.fftfreq(nx))*nx*(2*np.pi/lenx)
#    ny=np.shape(ar)[1];ky=nf.fftshift(nf.fftfreq(ny))*ny*(2*np.pi/leny)
 
#    far = nf.fftshift(nf.fftn(ar))/(nx*ny); fftea=0.5*np.abs(far)**2
#    ffteb = fftea
# ## DEFINE A TEMPORARY XY PLANE
#    if sumax==2:
#       nnx=nx; nny=ny
#       kkx=kx; kky=ky
# ## DEFINE THE KPERP VALUES AND CORRESPONDING SPECTRUM
#    fekp=np.zeros(min(nnx//2,nny//2))
#    kp=np.zeros((nnx,nny))
#    for x in range(nnx):
#       for y in range(nny):
#          kp[x,y]=np.sqrt(kkx[x]**2+kky[y]**2)
#    if nnx == 1:
#       dk=np.abs(kp[0,1]-kp[0,0])
#       kk=kp[0,nny//2:]
#    elif nny == 1:
#       dk=np.abs(kp[1,0]-kp[0,0])
#       kk=kp[nnx//2:,0]
#    else:
#       dk=np.abs(kp[1,0]-kp[0,0])
#       kk=kp[nnx//2,nny//2:]

#    for i in range(len(fekp)):
#       fekp[i]= np.sum(np.ma.MaskedArray(ffteb, ~((kp[nx//2,i+ny//2]-dk < kp) & (kp < kp[nx//2,i+ny//2]+dk))))

#    return kk,fekp/dk



# %%
%load_ext autoreload
%autoreload 2

# %%
from turbOS.sim.p3d.p3d import P3D
import matplotlib.pyplot as plt

# %%
import xarray as xr
run = P3D(
    "/archive/tulasi/MEGARUNS_DATA_SUBSET/149p6",
    filenum="000",
)
#419
ds = run.load_xarray(419, variables=['bz', 'ue', 'ui', 'E', 'ne'])
# ds_t = xr.open_dataset('../data/149p6_rs.nc')
# print(ds)
# %%

# kk, Ebz = PerpSpectrum(ds.bz, sumax=2, lenx=ds['x'].values[-1], leny=ds['y'].values[-1])

# %%
from turbOS.spectra.energy_spectrum import energy_spectrum
# from turbOS.filter import kfilter

kf = 50

Ek_B = energy_spectrum(
    ds.bz,
    method="parseval",
    remove_mean = True
)
Ek_B_L = energy_spectrum(
    ds.bz,
    method="legacy",
    remove_mean = True
)
# Ek_E = energy_spectrum(
#     ds.E,
#     method="parseval",
# )
# Ek_ue = energy_spectrum(
#     ds.ue,
#     method="parseval",
# )
# Ek_ui = energy_spectrum(
#     ds.ui,
#     method="parseval",
# 
# Ek_ne = energy_spectrum(
#     ds.ne,
#     method="parseval",
# )


# %%
import matplotlib.ticker as ticker

fig, ax = plt.subplots()

ax.tick_params(
    axis="both",
    which="both",
    direction="in",
    top=True,
    right=True,
    bottom=True,
    left=True
)

# ax.loglog(kk, Eb, c = 'red', ls = '-',label = rf'$B_Perp$')
ax.loglog(Ek_B.k, Ek_B, c = 'green', ls = '--',label = rf'$B$')

# ax.loglog(kk, Ebz, c = 'gray', ls = '-',label = rf'$B_\ell$')
# ax.loglog(Ek_B_L.k, Ek_B_L, c = 'red', ls = '--',label = rf'$B_\ell$')
# ax.loglog(Ek_E.k, Ek_E, c = 'blue', ls = '--',label = rf'$E$')
# ax.loglog(Ek_ue.k, Ek_ue, c = 'black', ls = '--',label = rf'$u_e$')
# ax.loglog(Ek_ui.k, Ek_ui, c = 'orange', ls = '--',label = rf'$u_i$')
# ax.loglog(Ek_ne.k, Ek_ne, c = 'purple', ls = '--',label = rf'$n_e$')



ax.set_xlim(4e-2, 1e2)
ax.set_ylim(1e-12, 1e0)
ax.legend(ncols = 2, loc = 'lower left', fontsize = 14)
ax.set_xlabel(r'$kd_i$')
ax.set_ylabel(r'$E(kd_i)$')

ax.yaxis.set_minor_locator(
    ticker.LogLocator(base=10.0, subs=(2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0), numticks=10)
)
ax.yaxis.set_minor_formatter(ticker.NullFormatter())
ax.loglog(Ek_B.k, Ek_B, c = 'green', ls = '--',label = rf'$B$')

# %%
### Parseval's Check

dims = ("x", "y")

dB = ds.bz - ds.bz.mean(dim=dims)
# dk = kk[1] - kk[0]

EB_real = 0.5 * (abs(dB)**2).mean(dim=dims)
EB_k = Ek_B.sum("k") * Ek_B.attrs["dk"]
EB_k_L = Ek_B_L.sum("k") * Ek_B_L.attrs["dk"]
# EBz_k_L = 0.5 * np.sum(Ebz) * dk

print(EB_real.values, EB_k.values, EB_k_L.values)