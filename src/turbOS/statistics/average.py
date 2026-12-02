import xarray as xr


def time_average(
    run,
    slices,
    variables,
    transform=None,
):
    """Compute a memory-efficient average over simulation snapshots."""

    slices = list(slices)

    if not slices:
        raise ValueError("slices cannot be empty")

    total = None

    for index in slices:

        ds = run.load_xarray(index, variables=variables)

        if transform is not None:
            ds = transform(ds)

        if total is None:
            total = ds
            attrs = ds.attrs.copy()
        else:
            if set(total.data_vars) != set(ds.data_vars):
                raise ValueError("Snapshot variables do not match")

            with xr.set_options(arithmetic_join="exact"):
                total = total + ds

    out = total / len(slices)

    attrs.pop("time", None)
    attrs.pop("snapshot", None)

    out.attrs = attrs
    out.attrs["n_averaged"] = len(slices)

    return out