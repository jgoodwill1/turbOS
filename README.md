
### Reusing labeled fields across diagnostics

Pass a scalar or vector `DataArray` from a simulation dataset. On a periodic
uniform x-y grid, the same field and coordinates drive both diagnostics.
A vector has a component dimension `c`. A time dimension is preserved.

```python
from turbOS.fields import increment, squared_magnitude
from turbOS.spectra import fft, energy_spectrum
from turbOS.statistics import structure_function

u = ds.ue
plane = ("x", "y")
E = energy_spectrum(u, dims=plane, remove_mean=True, density=False)
S = structure_function(u, [1, 2, 4, 8], orders=(2, 4), direction="x")
flatness = S.sel(order=4) / S.sel(order=2).where(S.sel(order=2) > 0)**2

# Build diagnostics from the same operations.
mode_power = squared_magnitude(fft(u, dims=plane))
du = increment(u, x=4)
S2_x4 = squared_magnitude(du).mean(plane)
```

`mode_power` is squared Fourier amplitude per mode. The Parseval spectrum
above removes the spatial mean and sums half the mode power in each shell.
For finite fields, `E.sum("k")` equals one half the mean squared fluctuation.
`S2_x4` equals the second-order directional structure function at four
x cells. Select `direction="radial"` to average over displacement directions
in each physical separation shell. For a large finite 2D snapshot with radial
orders 2 and 4, the existing `radial_structure_function` in
`turbOS.statistics.radial_sf` also provides an FFT estimator.
