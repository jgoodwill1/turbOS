"""Scale-dependent flatness from second- and fourth-order moments."""
from .structure_function import structure_function


def kurtosis(field, lags, direction='radial'):
    sf = structure_function(field, lags, orders=(2, 4),
                            direction=direction)
    S2 = sf.sel(order=2, drop=True)
    S4 = sf.sel(order=4, drop=True)
    return (S4 / S2.where(S2 > 0)**2).rename('kurtosis')
