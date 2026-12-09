"""
Minimal P3D reader.

Goals
-----
- Support legacy P3D movie files and newer HDF5 snapshots.
- Return a consistent xarray.Dataset with simulation and grid metadata.
- Keep file-format logic separate from scientific analysis.
- Support canonical variables such as B, E, ue, ui, Pe, Pi.
"""

from pathlib import Path

import numpy as np
import xarray as xr

from ..core.tensor import create_tensor
from ..core.vector import create_vector


# Native fields that can be read directly from P3D output.
PRIMITIVES = {
    "bx", "by", "bz",
    "ex", "ey", "ez",
    "jx", "jy", "jz",
    "jex", "jey", "jez",
    "jix", "jiy", "jiz",
    "ne", "ni", "rho",
    "pexx", "pexy", "pexz", "peyy", "peyz", "pezz",
    "pixx", "pixy", "pixz", "piyy", "piyz", "pizz",
}


# Canonical variables exposed to downstream turbos analysis.
# These map only to native P3D fields; derived assembly happens after loading.
CANONICAL_DEPENDENCIES = {
    "B":  ("bx", "by", "bz"),
    "E":  ("ex", "ey", "ez"),
    "J":  ("jx", "jy", "jz"),
    "Je": ("jex", "jey", "jez"),
    "Ji": ("jix", "jiy", "jiz"),

    # Velocity is derived directly from current and density.
    "ue": ("jex", "jey", "jez", "ne"),
    "ui": ("jix", "jiy", "jiz", "ni"),

    "Pe": ("pexx", "pexy", "pexz", "peyy", "peyz", "pezz"),
    "Pi": ("pixx", "pixy", "pixz", "piyy", "piyz", "pizz"),
}

CANONICAL_ALL = [
    "B", "E", "J", "Je", "Ji", "ue", "ui", "Pe", "Pi", "ne", "ni", "rho",
]


class P3D:
    """
    Small reader for P3D simulation output.

    Parameters
    ----------
    rundir : str or Path
        P3D run directory.
    filenum : str, default "000"
        Legacy movie-file number.
    snapshot_prefix : str, optional
        Restrict HDF5 discovery to one filename prefix when the directory
        contains multiple series with overlapping snapshot numbers.
    """

    def __init__(self, rundir, filenum="000", *, snapshot_prefix=None):
        self.rundir = Path(rundir).expanduser().resolve()
        self.name = self.rundir.name
        self.filenum = str(filenum).zfill(3)

        self.paramfile = self._find_paramfile()
        self.params = load_params(self.paramfile)

        # Make run parameters and derived grid properties available as attributes.
        for key, value in self.params.items():
            setattr(self, key, value)

        self._hdf_paths = self._discover_hdf5(snapshot_prefix)
        self.format = "hdf5" if self._hdf_paths else "movie"

        # Loaded lazily only for compressed legacy movie files.
        self._movie_log = None
        if self.format == "hdf5":
            self.snapshot_numbers = tuple(sorted(self._hdf_paths))
            self.numslices = len(self.snapshot_numbers)
        else:
            self.numslices = self._get_num_slices()
            self.snapshot_numbers = range(self.numslices)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load_xarray(self, slices, variables, *, by="index"):
        """
        Load one or more snapshots as a canonical xarray.Dataset.

        With by="index", slices are zero-based positions in snapshot_numbers.
        HDF5 snapshots are sorted numerically by their filename suffix. Use
        by="number" to select those suffixes directly. For movie files the
        number and index are the same.

        Dataset attributes contain file provenance and selected grid and
        simulation parameters. Full parameters are available in run.params.
        Snapshot index and time are attributes for a single snapshot. When
        loading multiple snapshots, they become coordinates, along with
        the filename snapshot number for HDF5 output.

        Examples
        --------
        ds = run.load_xarray(
            0,
            variables=["B", "ue", "Pe", "ne"],
        )

        ds = run.load_xarray(
            range(10),
            variables=["B", "Pe"],
        )
        """
        if by not in ("index", "number"):
            raise ValueError("by must be 'index' or 'number'.")

        if isinstance(variables, str):
            if variables == "all":
                variables = CANONICAL_ALL
            elif variables == "all_raw":
                variables = sorted(PRIMITIVES)
            else:
                variables = [variables]

        requested = list(variables)
        native = self._resolve_native(requested)

        if isinstance(slices, (int, np.integer)):
            return self._load_one(self._resolve_index(slices, by), requested, native)

        indices = [self._resolve_index(selection, by) for selection in slices]
        if not indices:
            raise ValueError("slices must contain at least one snapshot")
        datasets = [self._load_one(index, requested, native) for index in indices]

        # Snapshot-specific metadata belongs on the time axis, not in the
        # global attributes (which would otherwise describe the first slice).
        times = [ds.attrs["time"] for ds in datasets]

        ds = xr.concat(datasets, dim=xr.IndexVariable("time", times), join="exact")
        ds = ds.assign_coords(snapshot=("time", indices))
        if self.format == "hdf5":
            ds = ds.assign_coords(
                snapshot_number=("time", [self.snapshot_numbers[index] for index in indices])
            )
            ds.snapshot_number.attrs["long_name"] = "Snapshot number from filename"
        ds.attrs.pop("time", None)
        ds.attrs.pop("snapshot", None)
        ds.time.attrs["long_name"] = "Simulation time"
        ds.snapshot.attrs["long_name"] = "Snapshot index"

        return ds

    # Optional shorter alias.
    snapshot = load_xarray

    # ------------------------------------------------------------------
    # Format-independent snapshot path
    # ------------------------------------------------------------------

    def _resolve_index(self, selection, by):
        if not isinstance(selection, (int, np.integer)):
            raise TypeError("Snapshot selections must be integers.")
        if by == "number" and self.format == "hdf5":
            try:
                return self.snapshot_numbers.index(selection)
            except ValueError:
                raise KeyError(
                    f"Snapshot number {selection} is unavailable. See run.snapshot_numbers."
                ) from None
        if not 0 <= selection < self.numslices:
            raise IndexError(
                f"Snapshot index {selection} is outside the available range "
                f"0 through {self.numslices - 1}."
            )
        return int(selection)

    def _load_one(self, index, requested, native):
        if self.format == "hdf5":
            number = self.snapshot_numbers[index]
            raw = self._load_hdf5(self._hdf_paths[number], native)
        else:
            raw = self._load_movie(index, native)

        ds = self._canonicalize(raw, requested)

        ds.attrs = {
            "rundir": str(self.rundir),
            "paramfile": str(self.paramfile),
            "filenum": self.filenum,
            "numslices": self.numslices,
            "snapshot": index,
            "time": raw.attrs["time"],
        }
        ds.attrs.update({
            key: self.params[key]
            for key in (
                "ppg", "maxparticles", "nx", "ny", "nz", "lx", "ly", "lz",
                "c_2", "m_e", "dt", "dx", "ny_local", "dy",
            )
            if key in self.params
        })

        # Retain geometry when a field is extracted as a DataArray.
        grid = self._grid_attrs()
        for name in ds.data_vars:
            ds[name].attrs.update(grid)

        for axis in ("x", "y", "z"):
            if axis in ds.coords:
                ds[axis].attrs.update({
                    "long_name": f"{axis} position",
                    "spacing": grid[f"d{axis}"],
                    "domain_length": grid[f"l{axis}"],
                    "grid_points": grid[f"n{axis}"],
                })

        return ds

    def _grid_attrs(self):
        """Global grid geometry from the P3D parameter file."""
        return {
            key: self.params[key]
            for key in ("nx", "ny", "nz", "lx", "ly", "lz",
                        "dx", "dy", "dz", "ndim")
        }

    def _resolve_native(self, requested):
        native = []

        for name in requested:
            deps = CANONICAL_DEPENDENCIES.get(name, (name,))

            for dep in deps:
                if dep not in PRIMITIVES:
                    raise ValueError(
                        f"Unknown variable {name!r}; "
                        f"{dep!r} is not a known native P3D field."
                    )

                if dep not in native:
                    native.append(dep)

        return native

    # ------------------------------------------------------------------
    # Legacy movie files
    # ------------------------------------------------------------------

    def _load_movie(self, index, variables):
        coords = self._coords()
        shape = (self.nx, self.ny, self.nz)

        data = {}

        for name in variables:
            path = self._movie_path(name)
            array = self._read_movie_field(path, name, index)

            if array.shape != shape:
                raise ValueError(
                    f"{name!r} has shape {array.shape}; expected {shape}"
                )

            data[name] = (("x", "y", "z"), array)

        ds = xr.Dataset(data, coords=coords)
        ds.attrs["time"] = index * self.dtmovie

        return ds.squeeze(drop=True)

    def _movie_path(self, name):
        direct = self.rundir / name

        if direct.is_file():
            return direct

        staged = (
            self.rundir
            / "staging"
            / f"movie.{name}.{self.filenum}"
        )

        if staged.is_file():
            return staged

        raise FileNotFoundError(
            f"Could not find legacy movie field {name!r}"
        )

    def _read_movie_field(self, path, name, index):
        n = self.nx * self.ny * self.nz
        shape = (self.nx, self.ny, self.nz)

        dtype_info = {
            "b":  (np.uint8,   1),
            "bb": (np.int16,   2),
            "f":  (np.float32, 4),
            "d":  (np.float64, 8),
        }

        if self.data_type not in dtype_info:
            raise ValueError(
                f"Unsupported P3D data_type {self.data_type!r}"
            )

        dtype, bytes_per_value = dtype_info[self.data_type]
        offset = index * n * bytes_per_value

        with path.open("rb") as f:
            f.seek(offset)
            values = np.fromfile(f, dtype=dtype, count=n)

        if values.size != n:
            raise IndexError(
                f"Snapshot {index} is incomplete or absent in {path}"
            )

        values = values.reshape(shape, order="F")

        # Legacy byte-compressed movie data require min/max reconstruction.
        if self.data_type in ("b", "bb"):
            vmin, vmax = self._movie_minmax(name, index)

            if self.data_type == "b":
                values = vmin + (vmax - vmin) * values / 255.0
            else:
                # Preserve the normalization used by the legacy reader.
                values = (
                    vmin
                    + (vmax - vmin)
                    * (values + 32678.0)
                    / 65535.0
                )

        return values.astype(np.float64, copy=False)

    def _movie_minmax(self, name, index):
        if self._movie_log is None:
            log_path = self.rundir / "log"

            if not log_path.is_file():
                log_path = (
                    self.rundir
                    / "staging"
                    / f"movie.log.{self.filenum}"
                )

            if not log_path.is_file():
                raise FileNotFoundError(
                    "Compressed movie data require a movie log file."
                )

            self._movie_log = np.loadtxt(log_path, ndmin=2)

        if name not in self.logvars:
            raise KeyError(
                f"{name!r} is not present in movie log variable list"
            )

        row = index * len(self.logvars) + self.logvars.index(name)
        return self._movie_log[row]

    # ------------------------------------------------------------------
    # HDF5 snapshots
    # ------------------------------------------------------------------

    def _load_hdf5(self, path, variables):
        import h5py

        with h5py.File(path, "r") as h5:
            coords = {
                "x": np.asarray(h5["xx"][()]),
                "y": np.asarray(h5["yy"][()]),
                "z": np.asarray(h5["zz"][()]),
            }

            shape = (self.nx, self.ny, self.nz)
            data = {}

            for name in variables:
                if name not in h5:
                    raise KeyError(
                        f"{name!r} not found in {path.name}"
                    )

                array = h5[name][...]

                if array.shape != shape:
                    raise ValueError(
                        f"{name!r} has shape {array.shape}; "
                        f"expected {shape}"
                    )

                data[name] = (("x", "y", "z"), array)

            time = float(h5["time"][()])

        ds = xr.Dataset(data, coords=coords)
        ds.attrs["time"] = time

        return ds.squeeze(drop=True)

    # ------------------------------------------------------------------
    # Canonical xarray representation
    # ------------------------------------------------------------------

    def _canonicalize(self, raw, requested):
        out = xr.Dataset(
            attrs=raw.attrs.copy()
        )

        for name in requested:
            if name in raw:
                out[name] = raw[name]

            elif name in ("B", "E", "J", "Je", "Ji"):
                out[name] = _vector(
                    raw,
                    CANONICAL_DEPENDENCIES[name],
                    name,
                )

            elif name == "ue":
                out[name] = create_vector(
                    -raw["jex"] / raw["ne"],
                    -raw["jey"] / raw["ne"],
                    -raw["jez"] / raw["ne"],
                    name,
                )

            elif name == "ui":
                out[name] = create_vector(
                    raw["jix"] / raw["ni"],
                    raw["jiy"] / raw["ni"],
                    raw["jiz"] / raw["ni"],
                    name,
                )

            elif name in ("Pe", "Pi"):
                out[name] = create_tensor(
                    *(raw[field] for field in CANONICAL_DEPENDENCIES[name]),
                    name=name,
                )

            else:
                raise KeyError(
                    f"Could not construct requested variable {name!r}"
                )

        return out

    # ------------------------------------------------------------------
    # Setup helpers
    # ------------------------------------------------------------------

    def _find_paramfile(self):
        candidates = [
            self.rundir / f"param_{self.name}",
            self.rundir / "staging" / f"param_{self.name}",
            self.rundir / "paramfile",
        ]

        for path in candidates:
            if path.is_file():
                return path

        raise FileNotFoundError(
            f"No P3D parameter file found in {self.rundir}"
        )

    def _discover_hdf5(self, snapshot_prefix):
        paths = {}
        for path in sorted(self.rundir.glob("*.dat")):
            prefix, _, suffix = path.stem.rpartition(".")
            if snapshot_prefix is not None and prefix != snapshot_prefix:
                continue
            if not (suffix.isascii() and suffix.isdecimal() and path.is_file()):
                continue
            with path.open("rb") as stream:
                if stream.read(8) != b"\x89HDF\r\n\x1a\n":
                    continue

            number = int(suffix)
            if number in paths:
                raise ValueError(
                    f"Duplicate P3D snapshot number {number}: "
                    f"{paths[number].name} and {path.name}. "
                    "If these are different series, select snapshot_prefix."
                )
            paths[number] = path

        if snapshot_prefix is not None and not paths:
            raise FileNotFoundError(f"No HDF5 snapshots with prefix {snapshot_prefix!r} in {self.rundir}.")
        return paths

    def _coords(self):
        return {
            "x": np.arange(self.nx) * self.dx,
            "y": np.arange(self.ny) * self.dy,
            "z": np.arange(self.nz) * self.dz,
        }
    
    def _get_num_slices(self):
        # Legacy movie files store successive snapshots as fixed-size records.
        sample = self._movie_path("bx")

        bytes_per_value = {
            "b": 1,
            "bb": 2,
            "f": 4,
            "d": 8,
        }[self.data_type]

        bytes_per_slice = (
            self.nx
            * self.ny
            * self.nz
            * bytes_per_value
        )

        return sample.stat().st_size // bytes_per_slice


# ----------------------------------------------------------------------
# Canonical field builders
# ----------------------------------------------------------------------

def _vector(ds, names, name):
    return create_vector(*(ds[field] for field in names), name=name)


# ----------------------------------------------------------------------
# Parameter file
# ----------------------------------------------------------------------

def load_params(paramfile):
    params = {}

    with open(paramfile) as f:
        for line in f:
            parts = line.split()

            if (
                len(parts) < 2
                or parts[0] != "#define"
            ):
                continue

            key = parts[1]

            if len(parts) == 2:
                value = True
            else:
                raw = parts[2]

                try:
                    value = int(raw)
                except ValueError:
                    try:
                        value = float(raw)
                    except ValueError:
                        value = raw

            params[key] = value

    # Data type.
    if "eight_byte" in params:
        params["data_type"] = "d"
    elif "four_byte" in params:
        params["data_type"] = "f"
    elif "double_byte" in params:
        params["data_type"] = "bb"
    else:
        params["data_type"] = "b"

    # Movie cadence.
    if "n_movieout" in params:
        params["dtmovie"] = (
            params["n_movieout"] * params["dt"]
        )
    else:
        params["dtmovie"] = params["movieout"]

    # Global grid. Preserve the original per-process grid sizes as well.
    for axis in ("x", "y", "z"):
        n = f"n{axis}"
        params[f"{n}_local"] = int(params[n])
        params[n] = int(params[f"pe{axis}"] * params[n])
        params[f"d{axis}"] = params[f"l{axis}"] / params[n]

    # Number of non-singleton spatial dimensions (e.g. 2 for 2D3V).
    params["ndim"] = sum(params[n] > 1 for n in ("nx", "ny", "nz"))

    # Needed only for byte-compressed legacy movie output.
    movie_header = params.get("movie_header")

    movie_logvars = {
        '"movie2dC.h"': [
            "rho", "jx", "jy", "jz",
            "bx", "by", "bz",
            "ex", "ey", "ez",
            "ne", "jex", "jey", "jez",
            "pexx", "peyy", "pezz",
            "pexy", "peyz", "pexz",
            "ni",
            "pixx", "piyy", "pizz",
            "pixy", "piyz", "pixz",
        ],
        '"movie4b.h"': [
            "rho", "jx", "jy", "jz",
            "bx", "by", "bz",
            "ex", "ey", "ez",
            "ne", "jex", "jey", "jez",
            "pexx", "peyy", "pezz",
            "pexz", "peyz", "pexy",
            "ni", "jix", "jiy", "jiz",
            "pixx", "piyy", "pizz",
            "pixz", "piyz", "pixy",
        ],
        '"movie2dD.h"': [
            "rho", "jx", "jy", "jz",
            "bx", "by", "bz",
            "ex", "ey", "ez",
            "ne", "jex", "jey", "jez",
            "pexx", "peyy", "pezz",
            "pexy", "peyz", "pexz",
            "ni", "jix", "jiy", "jiz",
            "pixx", "piyy", "pizz",
            "pixy", "piyz", "pixz",
        ],
        '"movie_pic3.0.h"': [
            "rho", "jx", "jy", "jz",
            "bx", "by", "bz",
            "ex", "ey", "ez",
            "ne", "jex", "jey", "jez",
            "pexx", "peyy", "pezz",
            "pexy", "peyz", "pexz",
            "ni", "jix", "jiy", "jiz",
            "pixx", "piyy", "pizz",
            "pixy", "piyz", "pixz",
        ],
    }

    params["logvars"] = movie_logvars.get(
        movie_header,
        [],
    )

    return params
