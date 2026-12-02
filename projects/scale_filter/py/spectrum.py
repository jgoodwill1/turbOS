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
ds = run.load_xarray(419, variables=['B', 'ue', 'ui', 'E'])
ds_t = xr.open_dataset('../data/149p6_rs.nc')
print(ds)

# %%
# kk, Ebx = PerpSpectrum(ds['B'].sel(c='x'), sumax=2, lenx=ds['x'].values[-1], leny=ds['y'].values[-1])
# kk, Eby = PerpSpectrum(ds['B'].sel(c='y'), sumax=2, lenx=ds['x'].values[-1], leny=ds['y'].values[-1])
# kk, Ebz = PerpSpectrum(ds['B'].sel(c='z'), sumax=2, lenx=ds['x'].values[-1], leny=ds['y'].values[-1])

# Eb = Ebx + Eby + Ebz

from turbOS.spectrum import energy_spectrum
from turbOS.filter import kfilter

kf = 50
kk, Eb = energy_spectrum(ds['B'], sumax=2, lenx=ds['x'].values[-1], leny=ds['y'].values[-1])
kk, Eb_t = energy_spectrum(ds_t['B'], sumax=2, lenx=ds['x'].values[-1], leny=ds['y'].values[-1])

kk, Ee = energy_spectrum(ds['E'], sumax=2, lenx=ds['x'].values[-1], leny=ds['y'].values[-1])
kk, Ee_t = energy_spectrum(ds_t['E'], sumax=2, lenx=ds['x'].values[-1], leny=ds['y'].values[-1])

kk, Eue = energy_spectrum(ds['ue'], sumax=2, lenx=ds['x'].values[-1], leny=ds['y'].values[-1])
kk, Eue_t = energy_spectrum(ds_t['ue'], sumax=2, lenx=ds['x'].values[-1], leny=ds['y'].values[-1])

kk, Eui = energy_spectrum(ds['ui'], sumax=2, lenx=ds['x'].values[-1], leny=ds['y'].values[-1])
kk, Eui_t = energy_spectrum(ds_t['ui'], sumax=2, lenx=ds['x'].values[-1], leny=ds['y'].values[-1])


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


ax.loglog(kk, Eb, c = 'blue', ls = '--',label = rf'$B$')
ax.loglog(kk, Eb_t, c = 'darkblue', ls = '-',label = rf'$\langle B \rangle_t$')

ax.loglog(kk, Ee, c = 'gray', ls = '--',label = rf'$E$')
ax.loglog(kk, Ee_t, c = 'black', ls = '-',label = rf'$\langle E \rangle_t$')

ax.loglog(kk, Eue, c = 'red', ls = '--',label = rf'$u_e$')
ax.loglog(kk, Eue_t, c = 'darkred', ls = '-',label = rf'$\langle u_e \rangle_t$')

ax.loglog(kk, Eui, c = 'green', ls = '--',label = rf'$u_i$')
ax.loglog(kk, Eui_t, c = 'darkgreen', ls = '-',label = rf'$\langle u_i \rangle_t$')

ax.set_xlim(4e-2, 1e2)
ax.set_ylim(1e-12, 1e0)
ax.legend(ncols = 2, loc = 'lower left', fontsize = 14)
ax.set_xlabel(r'$kd_i$')
ax.set_ylabel(r'$E(kd_i)$')

ax.yaxis.set_minor_locator(
    ticker.LogLocator(base=10.0, subs=(2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0), numticks=10)
)
ax.yaxis.set_minor_formatter(ticker.NullFormatter())


fig.savefig('../fig/es.png', dpi = 300)
fig.show()

# %%
# import numpy as np
# import numpy.fft as nf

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

# import numpy as np
# import xarray as xr


# def check_parseval(ar, lenx=2*np.pi, leny=2*np.pi):
#     """
#     Check Parseval's theorem for a scalar or vector field.

#     Accepts:
#         scalar: (x, y)
#         vector: (x, y, c)
#     """

#     dims = ("x", "y", "c") if "c" in ar.dims else ("x", "y")
#     arr = ar.transpose(*dims).to_numpy()

#     nx, ny = arr.shape[:2]

#     # Remove spatial mean, independently for each component
#     arr = arr - np.mean(arr, axis=(0, 1), keepdims=True)

#     # 1. Real-space fluctuation energy
#     E_real = 0.5 * np.mean(
#         np.sum(np.abs(arr)**2, axis=-1)
#         if arr.ndim == 3 else np.abs(arr)**2
#     )

#     # 2. Fourier-space energy
#     far = np.fft.fftn(arr, axes=(0, 1)) / (nx * ny)

#     E_fourier = 0.5 * np.sum(np.abs(far)**2)

#     # 3. Your original shell-integrated spectrum
#     kk, Ek = energy_spectrum(
#         ar, lenx=lenx, leny=leny
#     )

#     kx = np.fft.fftshift(np.fft.fftfreq(nx)) * nx * (2*np.pi/lenx)
#     ky = np.fft.fftshift(np.fft.fftfreq(ny)) * ny * (2*np.pi/leny)

#     kp = np.sqrt(kx[:, None]**2 + ky[None, :]**2)

#     dk = np.abs(kp[1, 0] - kp[0, 0])

#     E_spectrum = np.sum(Ek) * dk

#     # Relative errors
#     err_fourier = abs(E_fourier - E_real) / E_real
#     err_spectrum = abs(E_spectrum - E_real) / E_real

#     print(f"Real-space energy:    {E_real:.12e}")
#     print(f"Fourier-space energy: {E_fourier:.12e}")
#     print(f"Integrated spectrum:  {E_spectrum:.12e}")
#     print()
#     print(f"FFT Parseval error:   {err_fourier:.3e}")
#     print(f"Spectrum error:       {err_spectrum:.3e}")

#     return {
#         "E_real": E_real,
#         "E_fourier": E_fourier,
#         "E_spectrum": E_spectrum,
#         "err_fourier": err_fourier,
#         "err_spectrum": err_spectrum,
#     }


# %%
# result = check_parseval(
#     ds_t["B"].sel(c='x'),
#     lenx=ds['x'].values[-1],
#     leny=ds['x'].values[-1]
# )

# %%
# kk, Ek_og = PerpSpectrum(ds_t["B"].sel(c='x'), sumax=2, lenx=ds['x'].values[-1], leny=ds['x'].values[-1])
# kk, Ek_new = energy_spectrum(ds_t["B"].sel(c='x'), sumax=2, lenx=ds['x'].values[-1], leny=ds['x'].values[-1])

# %%



