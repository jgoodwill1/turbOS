"""Synthetic checks independent of P3D data files."""
import numpy as np
import pytest
import xarray as xr

from turbOS.fields import increment, squared_magnitude
from turbOS.spectra import energy_spectrum, fft
from turbOS.spectrum import energy_spectrum as original_spectrum
from turbOS.statistics import structure_function


@pytest.fixture
def field():
    values = np.random.default_rng(14).normal(size=(2, 7, 3, 8))
    return xr.DataArray(values, dims=("time", "y", "c", "x"),
                        coords={"x": np.arange(8)*0.5, "y": np.arange(7)*2.,
                                "c": ["z", "x", "y"], "time": [4, 9]})


@pytest.mark.parametrize("vector", [True, False])
def test_diagnostics(field, vector):
    f = field if vector else field.sel(c="z", drop=True)
    axes = ("x", "y")
    energy = energy_spectrum(f, dims=axes, density=False)
    expected = squared_magnitude(f-f.mean(axes)).mean(axes)/2
    xr.testing.assert_allclose(energy.sum("k"), expected)
    xr.testing.assert_allclose(squared_magnitude(fft(f, dims=axes)).sum(("k_x", "k_y")),
                               squared_magnitude(f).mean(axes))
    sf = structure_function(f, [0, 2], direction="y")
    assert sf.dims == ("time", "order", "ell")
    np.testing.assert_array_equal(sf.ell, [0, 4])
    expected = squared_magnitude(f.roll(y=-2)-f).mean(axes)
    xr.testing.assert_allclose(sf.sel(ell=4, order=2, drop=True), expected)


def test_legacy(field):
    f = field.isel(time=0, drop=True)
    k, energy = original_spectrum(f, lenx=4, leny=14)
    result = energy_spectrum(f, method="legacy", lengths=(4, 14))
    np.testing.assert_allclose(result.k, k)
    np.testing.assert_allclose(result, energy)


def test_radial(field):
    f = field.isel(time=0, c=0, drop=True)
    # Enumerate all grid offsets inside the open physical shell.
    shifts = [(i, j) for i in range(-5, 6) for j in range(-2, 3)
              if abs(np.hypot(i*.5, j*2)-2) < .25]
    ref = np.mean([((np.roll(f.values, (-j, -i), axis=(0, 1))-f.values)**2).mean()
                   for i, j in shifts])
    sf = structure_function(f, [4], orders=[2])
    np.testing.assert_allclose(sf.item(), ref)


def test_integer_increment():
    f = xr.DataArray(np.array([255, 0], dtype="uint8"), dims="x")
    np.testing.assert_array_equal(increment(f, x=1), [-255, 255])


def test_lazy(field):
    pytest.importorskip("dask.array")
    lazy = field.chunk({"time": 1, "c": 1})
    for diagnostic in (lambda f: energy_spectrum(f, dims=("x", "y")),
                       lambda f: structure_function(f, [1], direction=(1, 1))):
        result = diagnostic(lazy)
        assert result.chunks is not None
        xr.testing.assert_allclose(result.compute(), diagnostic(field))


def test_single_mode_links_spectrum_and_increments():
    n, mode = 32, 3
    x = 2*np.pi*np.arange(n)/n
    wave = xr.DataArray(np.tile(np.cos(mode*x), (4, 1)), dims=("y", "x"),
                        coords={"x": x, "y": np.arange(4.)})
    energy = energy_spectrum(wave, dims="x", density=False)
    np.testing.assert_allclose(energy.sel(k=mode), 0.25)
    lags = [1, 3, 7]
    sf = structure_function(wave, lags, orders=(2,), direction="x")
    np.testing.assert_allclose(sf.values.ravel(), 1-np.cos(mode*x[lags]))
