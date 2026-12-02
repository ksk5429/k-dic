"""MAT export: MATLAB v5 and v7.3 files of a result's canonical arrays (plan S7b track W, W2; KR-110; FR-024, KR-201).

* ``write_mat(path, arrays, meta, *, version)``: version "5" through ``scipy.io.savemat``; version "7.3" as MATLAB's
  HDF5 form: a 512-byte userblock holding the MAT header (text "MATLAB 7.3 MAT-file", version 0x0200, endian "IM"),
  each numeric array a dataset with its ``MATLAB_class`` attribute (bool as uint8 "logical" with
  ``MATLAB_int_decode`` 1), written transposed because MATLAB reads HDF5 dimensions in reverse, so MATLAB sees the
  array's own shape. Every file also holds the char variable ``kdic_json``: the schema, ``release_identity()``, the
  caller's ``meta`` (lab label, code identity, settings_id), the order, dtype and shape of every array, and the text
  arrays (image names and hashes, ``meta_json``), which MATLAB keeps as char.
* ``read_mat(path)``: the arrays back, in the written order, with their dtypes and shapes (the round trip is bit-exact,
  KR-110 :1036); ``read_kdic_json(path)``: that variable.
Files are deterministic (no time stamps; HDF5 ``track_times`` off) and never rewritten.
Provenance: written from plans/S7B_TRACKS.md track W (W2), KDIC_REQUIREMENTS.md KR-110, the scipy.io.savemat and h5py
documentation, and the published MAT-file v7.3 layout (HDF5 with a 512-byte userblock and MATLAB_class attributes);
no third-party code.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Mapping

import numpy as np

STATE = "built"
STUBS = ()
VERSIONS = ("5", "7.3")
SCHEMA = "kdic-mat/1"
JSON_NAME = "kdic_json"
_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,62}")
_CLASS = {"f8": "double", "f4": "single", "i1": "int8", "i2": "int16", "i4": "int32", "i8": "int64", "u1": "uint8",
          "u2": "uint16", "u4": "uint32", "u8": "uint64", "b1": "logical"}
_HEADER = b"MATLAB 7.3 MAT-file, Platform: K-DIC, Created by: kdic.io.mat HDF5 schema 1.00 ."
_HEADER5 = b"MATLAB 5.0 MAT-file, Platform: K-DIC, Created by: kdic.io.mat"   # replaces savemat's dated text
_HDF5 = b"\x89HDF\r\n\x1a\n"


def _code(a: np.ndarray) -> str:
    return f"{a.dtype.kind}{a.dtype.itemsize}"


def _document(arrays: Mapping[str, np.ndarray], meta: Mapping) -> tuple[dict, dict[str, np.ndarray]]:
    from kdic.release import release_identity  # noqa: PLC0415
    numeric, layout, text = {}, [], {}
    for name, a in arrays.items():
        if not _NAME.fullmatch(name) or name == JSON_NAME:
            raise ValueError(f"MAT export: {name!r} is not a MATLAB name (a letter, then letters, digits or _; "
                             f"at most 63; not {JSON_NAME!r})")
        a = np.asarray(a)
        layout.append({"name": name, "dtype": a.dtype.str, "shape": list(a.shape)})
        if a.dtype.kind == "U":
            text[name] = a.tolist()
        elif _code(a) in _CLASS:
            numeric[name] = a
        else:
            raise ValueError(f"MAT export: array {name!r} has dtype {a.dtype}, which has no MATLAB class here")
    doc = {"schema": SCHEMA, "release": release_identity(), "meta": dict(meta), "arrays": layout, "text": text}
    return doc, numeric


def _new(path) -> Path:
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} exists; results are never rewritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _write_v73(path: Path, numeric: Mapping[str, np.ndarray], doc_text: str) -> None:
    import h5py  # noqa: PLC0415
    with h5py.File(path, "w", userblock_size=512, libver="earliest") as h5:
        for name, a in numeric.items():
            data = np.ascontiguousarray(a.T).astype(np.uint8) if a.dtype == np.bool_ else np.ascontiguousarray(a.T)
            ds = h5.create_dataset(name, data=data, track_times=False)
            ds.attrs["MATLAB_class"] = np.bytes_(_CLASS[_code(a)])
            if a.dtype == np.bool_:
                ds.attrs["MATLAB_int_decode"] = np.int32(1)
        chars = np.frombuffer(doc_text.encode("utf-16-le"), dtype=np.uint16).reshape(-1, 1)
        ds = h5.create_dataset(JSON_NAME, data=chars, track_times=False)
        ds.attrs["MATLAB_class"] = np.bytes_("char")
        ds.attrs["MATLAB_int_decode"] = np.int32(2)
    header = _HEADER.ljust(116, b" ") + b"\x00" * 8 + b"\x00\x02IM"
    with open(path, "r+b") as fh:
        fh.write(header.ljust(512, b"\x00"))


def _derived(doc: dict, numeric: dict, derived: Mapping[str, np.ndarray] | None) -> None:
    """Add the derived numeric variables (the mm columns; RQ6, D-166c) to the file and list them under "derived",
    apart from "arrays", so `read_mat` still returns the canonical set alone."""
    for name, a in (derived or {}).items():      # no "derived" key without one: such a file is as it always was
        a = np.asarray(a)
        if not _NAME.fullmatch(name) or name in numeric or name == JSON_NAME or _code(a) not in _CLASS:
            raise ValueError(f"MAT export: derived array {name!r} ({a.dtype}) cannot be written beside the record")
        numeric[name] = a
        doc.setdefault("derived", []).append({"name": name, "dtype": a.dtype.str, "shape": list(a.shape)})


def write_mat(path, arrays: Mapping[str, np.ndarray], meta: Mapping, *, version: str) -> Path:
    """A new MAT file of `arrays` and `meta` (version "5" or "7.3"; module docstring)."""
    return write_mat_derived(path, arrays, meta, None, version=version)


def write_mat_derived(path, arrays: Mapping[str, np.ndarray], meta: Mapping,
                      derived: Mapping[str, np.ndarray] | None, *, version: str) -> Path:
    """`write_mat` with extra numeric variables `derived` (the mm columns of a run with an image scale; RQ6,
    D-166c), listed apart under "derived" and read by `read_derived`; None or {}: the file `write_mat` writes."""
    if version not in VERSIONS:
        raise ValueError(f"MAT export: version {version!r} is not one of {VERSIONS}")
    doc, numeric = _document(arrays, meta)
    _derived(doc, numeric, derived)
    text = json.dumps(doc, sort_keys=True, ensure_ascii=False)
    path = _new(path)
    if version == "5":
        from scipy.io import savemat  # noqa: PLC0415
        savemat(path, {**numeric, JSON_NAME: text}, format="5", do_compression=False, oned_as="row")
        with open(path, "r+b") as fh:          # the 116-byte header text: savemat writes time.asctime() there
            fh.write(_HEADER5.ljust(116, b" "))
    else:
        _write_v73(path, numeric, text)
    return path


def _is_v73(path: Path) -> bool:
    with open(path, "rb") as fh:
        head = fh.read(520)
    return head[512:520] == _HDF5


def read_kdic_json(path) -> dict:
    """The ``kdic_json`` variable of a file written by `write_mat`."""
    path = Path(path)
    if _is_v73(path):
        import h5py  # noqa: PLC0415
        with h5py.File(path, "r") as h5:
            return json.loads(np.asarray(h5[JSON_NAME]).astype(np.uint16).tobytes().decode("utf-16-le"))
    from scipy.io import loadmat  # noqa: PLC0415
    return json.loads(str(loadmat(path, variable_names=[JSON_NAME])[JSON_NAME][0]))


def _read(path: Path, doc: dict, entries: list) -> dict[str, np.ndarray]:
    names = [e["name"] for e in entries if e["name"] not in doc["text"]]
    if _is_v73(path):
        import h5py  # noqa: PLC0415
        with h5py.File(path, "r") as h5:
            raw = {n: np.asarray(h5[n]).T for n in names}
    else:
        from scipy.io import loadmat  # noqa: PLC0415
        raw = loadmat(path, variable_names=names)
    out = {}
    for e in entries:
        dtype, shape = np.dtype(e["dtype"]), tuple(e["shape"])
        value = np.array(doc["text"][e["name"]], dtype=dtype) if e["name"] in doc["text"] else raw[e["name"]]
        out[e["name"]] = np.asarray(value).astype(dtype, copy=False).reshape(shape)
    return out


def read_mat(path) -> dict[str, np.ndarray]:
    """The arrays of a MAT file written by `write_mat`, in order, with their dtypes and shapes."""
    path = Path(path)
    doc = read_kdic_json(path)
    return _read(path, doc, doc["arrays"])


def read_derived(path) -> dict[str, np.ndarray]:
    """The derived variables of a MAT file (the mm columns of a run with an image scale); {} when it has none."""
    path = Path(path)
    doc = read_kdic_json(path)
    return _read(path, doc, doc["derived"]) if doc.get("derived") else {}
