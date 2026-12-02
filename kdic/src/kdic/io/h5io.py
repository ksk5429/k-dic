"""A simple in-memory HDF5 writer and reader for result arrays (plan S7; KR-110; ARCH 3 `io/h5io.py`; the chunked,
resumable series store is plan S13's `io/h5store.py`).

Provenance: written by the S7 track C builder from the h5py documentation of datasets, attributes and property
lists (specification level); no third-party code.

- Root datasets hold the arrays; `read_h5` returns exactly them (name, dtype, shape and bytes), so a round trip is
  bit-exact. Text arrays are stored as UTF-8 strings and come back as numpy unicode arrays; booleans as uint8 0/1
  datasets with the attribute `kdic_dtype = "bool"` and come back as numpy bool (lead ruling 105 (c)(3): an HDF5
  enum, h5py's own boolean type, reaches MATLAB's h5read as a cell of 'TRUE'/'FALSE' text, not an array).
- No object carries a time stamp (`track_times=False` on every dataset, a group property list with times off), so
  the same arrays give the same bytes.
- Optional groups hold derived arrays (for example the mm columns); they are written but not returned by `read_h5`.
- A file is never rewritten (mode "x").
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping

import h5py
import numpy as np

UNIT_ATTR = "unit"
DTYPE_ATTR, BOOL = "kdic_dtype", "bool"      # a boolean dataset: uint8 0/1 with this attribute (ruling 105 (c)(3))
_KINDS = "fiub"                      # numeric and boolean dtypes are stored as they are; "U" as UTF-8 text


def _checked(name: str, value) -> np.ndarray:
    a = np.asarray(value)
    if a.dtype.kind not in _KINDS + "U":
        raise TypeError(f"array {name!r} has dtype {a.dtype}; HDF5 export takes numbers, booleans and text only")
    return a


def _put(group: h5py.Group, name: str, a: np.ndarray, unit: str | None) -> None:
    boolean = a.dtype.kind == "b"
    if boolean:
        a = a.astype(np.uint8)
    if a.dtype.kind == "U":
        data = a.astype(object) if a.ndim else str(a[()])
        ds = group.create_dataset(name, data=data, dtype=h5py.string_dtype("utf-8"), track_times=False)
    elif a.ndim and a.size:       # deflate with shuffle, chunked by h5py's own rule (a function of shape and dtype)
        ds = group.create_dataset(name, data=a, track_times=False, compression="gzip", compression_opts=4,
                                  shuffle=True)
    else:
        ds = group.create_dataset(name, data=a, track_times=False)
    if boolean:
        ds.attrs[DTYPE_ATTR] = BOOL
    if unit is not None:
        ds.attrs[UNIT_ATTR] = unit


def _new_group(f: h5py.File, name: str) -> h5py.Group:
    gcpl = h5py.h5p.create(h5py.h5p.GROUP_CREATE)
    gcpl.set_obj_track_times(False)
    return h5py.Group(h5py.h5g.create(f.id, name.encode("utf-8"), gcpl=gcpl))


def write_h5(path, arrays: Mapping[str, np.ndarray], *, attrs: Mapping[str, str] | None = None,
             units: Mapping[str, str] | None = None,
             groups: Mapping[str, Mapping[str, np.ndarray]] | None = None) -> Path:
    """Write `arrays` as root datasets of the new file `path`, with root text attributes `attrs`, a `unit`
    attribute per array named in `units`, and `groups` of derived arrays (each dataset unit taken from its name's
    suffix after the last "_", e.g. x_mm -> mm). Raises FileExistsError for an existing file."""
    path = Path(path)
    root = {k: _checked(k, v) for k, v in arrays.items()}
    extra = {g: {k: _checked(f"{g}/{k}", v) for k, v in members.items()} for g, members in (groups or {}).items()}
    units = dict(units or {})
    with h5py.File(path, "x") as f:
        for key, value in sorted((attrs or {}).items()):
            f.attrs[key] = str(value)
        for name in sorted(root):
            _put(f, name, root[name], units.get(name))
        for gname in sorted(extra):
            group = _new_group(f, gname)
            for name in sorted(extra[gname]):
                _put(group, name, extra[gname][name], name.rsplit("_", 1)[-1] if "_" in name else None)
    return path


def _get(ds: h5py.Dataset) -> np.ndarray:
    if h5py.check_string_dtype(ds.dtype) is not None:
        value = ds.asstr()[()]
        return np.array(value) if ds.shape == () else np.array(value.tolist())
    if ds.attrs.get(DTYPE_ATTR) == BOOL:
        return np.asarray(ds[()]).astype(bool)
    return np.asarray(ds[()])


def read_h5(path) -> dict[str, np.ndarray]:
    """The root datasets of a file written by `write_h5`, bit for bit."""
    with h5py.File(Path(path), "r") as f:
        return {name: _get(item) for name, item in f.items() if isinstance(item, h5py.Dataset)}


def read_group(path, group: str) -> dict[str, np.ndarray]:
    with h5py.File(Path(path), "r") as f:
        return {name: _get(item) for name, item in f[group].items()}


def read_attrs(path) -> dict[str, str]:
    with h5py.File(Path(path), "r") as f:
        return {k: str(v) for k, v in f.attrs.items()}


def read_units(path) -> dict[str, str]:
    with h5py.File(Path(path), "r") as f:
        return {name: str(item.attrs[UNIT_ATTR]) for name, item in f.items()
                if isinstance(item, h5py.Dataset) and UNIT_ATTR in item.attrs}
