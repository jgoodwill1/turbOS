import numpy as np
import xarray as xr


def structure_function(field, lags, orders=(2, 4), direction='radial'):
    """Compute radial or directional structure functions."""

    lags = np.asarray(lags, dtype=int)

    dx = float(field.x[1] - field.x[0])
    dy = float(field.y[1] - field.y[0])

    sf = np.zeros((len(orders), len(lags)))

    if direction == 'radial':
        # Generate all possible separation vectors
        nx = int(lags.max()) + 1
        ny = int(np.ceil(nx * dx / dy))

        lx, ly = np.meshgrid(
            np.arange(-nx, nx + 1),
            np.arange(-ny, ny + 1)
        )

        radius = np.sqrt((lx*dx)**2 + (ly*dy)**2)
        ells = lags * dx

    else:
        # Define the direction in grid-point units
        if direction == 'x':
            direction = (1, 0)
        elif direction == 'y':
            direction = (0, 1)

        ux, uy = direction
        ells = lags * dx

    for i, lag in enumerate(lags):

        if direction == 'radial':
            mask = np.abs(radius - ells[i]) < dx/2
            shifts = np.column_stack((lx[mask], ly[mask]))
        else:
            shifts = [(lag*ux, lag*uy)]

        for ix, iy in shifts:

            df = field.roll(x=-ix, y=-iy, roll_coords=False) - field

            if 'c' in df.dims:
                df = np.sqrt((df**2).sum('c'))
            else:
                df = np.abs(df)

            for j, p in enumerate(orders):
                sf[j, i] += float((df**p).mean())

        sf[:, i] /= len(shifts)

    return xr.DataArray(
        sf,
        dims=('order', 'ell'),
        coords={
            'order': list(orders),
            'ell': ells
        },
        name='structure_function'
    )
