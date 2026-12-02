"""Result files of Lab Release 1.0: CSV, NPZ (kdic-refresults/2) and HDF5, and reading them back (plan S7; KR-110;
spec 002 FR-024).

Provenance: written by the S7 interface builder (step I0) and the S7 track C builder from plans/S7_LAB_TRACKS.md
sections 1 and 3 (test C7) and KDIC_ARCHITECTURE.md 4.7 (specification level); no third-party code. A signature
change is the lead's, announced by notes file (kdic/tests/test_s7_interfaces.py pins them).

One canonical array set feeds all three formats: `result_arrays` = S1's `io.schema.to_refresults` (validated against
the contract) with the release identity added to `meta_json` (`meta.release`: name, label, version, code identity,
verification status). NPZ is that set through S1's deterministic `save_npz`; HDF5 holds it as root datasets (`io.h5io`,
track_times=False) with a `unit` attribute each and the label, code identity and settings_id as file attributes; CSV
holds it as one row per frame and point (frame-major), columns named with their units (x_px ... sigma_v_px,
cov_uv_px2), floats written by repr ("nan" for NaN), with comment lines for the label, the identity, the settings_id,
the units and the per-image arrays. A result of `kdic.analyse` also carries its `labels` block (what sigma means, an
upper bound in incremental mode, and the run warnings) as `meta.labels`, an HDF5 attribute each and CSV comment lines
("# sigma: ...", one "# warning: ..." per warning), and its applied acceptance rule (`acceptance` block: rule, k_acc
or tau, state, source) as `meta.acceptance`, with its words, status and basis and, where the configured acceptance
differs, the configured value, its origin and the difference (`kdic.report.acceptance.applied`) as
`meta.acceptance_statement`, an HDF5 attribute and a "# acceptance: ..." CSV line (lead rulings 13 and 25 (i)).
`meta.parameters.requested` holds the settings as configured (the result's `settings.requested`, as provenance.json's
settings.requested) and `.effective` the applied ones; `meta.provenance.settings_id` (and the HDF5 attribute and the CSV
line "settings_id") is the effective settings' id, and `requested_settings_id` the configured one, which
provenance.json and the run's job key use (lead ruling 42 (d)). With a scale in the settings, CSV, HDF5 and MAT add mm
columns (x_mm ...; first in the CSV, HDF5 group "mm", MAT variables listed under "derived"); they are derived and not
read back. Every file names the unit displacement is stated in (D-166c, RQ6): the CSV line "# displacement: ...", the
HDF5 attributes and the MAT stamp `displacement_unit` and `displacement` ("mm (...)" with the scale and its source
text, or "px (no image scale in this run ...)"). NPZ is the canonical px record and holds no derived array. `load_result` returns the canonical set from any
of the three files, bit for bit. MAT (plan S7b track W, KR-110): "mat" is MATLAB v5 and "mat73" the v7.3 HDF5 form,
both `kdic.io.mat` files of the canonical set with the CSV/HDF5 stamp (label, code identity, settings_id, release) in
their `kdic_json`; `load_result` reads either back bit for bit. A file is never rewritten.
With a matching verification record a run's file carries its scope state (unit SCOPE-LINE): `meta.scope` in the
result contract's form, and the state's text as the CSV line "# scope: ..." and the HDF5 and MAT stamp `scope`.
"""
from __future__ import annotations

import csv
import json
import os
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Mapping

import numpy as np

from kdic.analysis_profile import FIELD, analysis_profile
import kdic.flag_words as flag_words  # by full name: `from kdic import` would load kdic.api (kdic.__getattr__)
from kdic.core import compat
from kdic.io import marks_meta
from kdic.io.schema import load_npz, save_npz, to_refresults
from kdic.post.units import displacement_statement, mm_columns
from kdic.release import output_scope, release_identity
from kdic.report.acceptance import applied
from kdic.report.gpg_tables import DEFAULT_MARK
from kdic.settings import AnalysisSettings, GPGRuleWarning
from kdic.status import Status

if TYPE_CHECKING:
    from kdic.result import DisplacementResult

FORMATS = ("csv", "npz", "h5", "mat", "mat73")
EXTENSIONS = {"csv": (".csv",), "npz": (".npz",), "h5": (".h5", ".hdf5"), "mat": (".mat",), "mat73": (".mat",)}
MAT_VERSIONS = {"mat": "5", "mat73": "7.3"}                     # plan S7b track W (KR-110)
UNITS = {"x": "px", "y": "px", "u": "px", "v": "px", "sigma_u": "px", "sigma_v": "px", "sigma_native": "px",
         "cov_uv": "px^2", "status": "Status code", "flags": "Flag bits", "iterations": "count", "valid": "bool",
         "images": "path", "image_sha256": "sha256", "frame_index": "image index", "pair_ref_index": "image index",
         "frame_time": "s", "meta_json": "json"}
_SUFFIX = {"px": "_px", "px^2": "_px2"}
CSV_ORDER = ("x", "y", "u", "v", "sf_dudx", "sf_dudy", "sf_dvdx", "sf_dvdy", "dudx", "dudy", "dvdx", "dvdy",
             "native_exx", "native_eyy", "native_exy", "corr", "zncc", "znssd_ratio", "sigma_u", "sigma_v", "cov_uv",
             "sigma_native", "residual_norm", "status", "flags", "iterations", "valid")   # residual_norm: 105 (c)(2)
_HEADER_ARRAYS = ("images", "image_sha256", "frame_index", "pair_ref_index", "frame_time")
_INT_DTYPES = {"status": np.int16, "iterations": np.int16, "flags": np.uint16, "frame_index": np.int64,
               "pair_ref_index": np.int64}
_NAMES = {int(s): s.name for s in Status}


def column(name: str) -> str:
    """The CSV column of a kdic-refresults/2 array: its name with its unit (x -> x_px, cov_uv -> cov_uv_px2)."""
    return name + _SUFFIX.get(UNITS.get(name, ""), "")


_ARRAY_OF = {column(n): n for n in CSV_ORDER}


# ------------------------------------------------------------------ the canonical arrays
def _folder_state(result: DisplacementResult):
    """The scope state of the complete run folder the result names; None when it names none (unit SCOPE-LINE)."""
    from kdic.commands.report import folder_scope  # noqa: PLC0415
    from kdic.io.runstore import MANIFEST  # noqa: PLC0415
    folder = result.blocks.get("run_folder")
    if folder is None or not os.path.isfile(os.path.join(folder, MANIFEST)):     # isfile: False, never an OSError
        return None
    return folder_scope(folder)


def result_arrays(result: DisplacementResult, *, strain=None, image_paths=None,
                  scope_state=None) -> dict[str, np.ndarray]:
    """The kdic-refresults/2 arrays of `result` (S1 `to_refresults`) with the release identity in `meta_json`.

    Needs the result's `settings` block (the effective echo; its "requested", the settings as configured, when the
    result records them) and `grid` block (image shape, ROI pixels), as `kdic.analyse` writes them. strain: a
    `StrainResult` (the settings' QOI, GPG row A9, must name a strain). scope_state: the run's scope state; None:
    that of its run folder when the folder is complete. `meta.scope` is written only for a run inside or outside
    the verified scope (`release.output_scope`)."""
    for need in ("settings", "grid"):
        if need not in result.blocks:
            raise ValueError(f"the result has no {need!r} block; export a result of kdic.analyse")
    configured = result.blocks["settings"].get("requested")          # the settings as configured (ruling 25 (i))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", GPGRuleWarning)
        settings = AnalysisSettings.from_document(result.blocks["settings"])
        requested = None if configured is None else AnalysisSettings.from_dict(configured)
    if strain is not None and not settings.qoi.has_strain:
        raise ValueError("strain columns need a strain QOI in the result's settings (GPG row A9 names the strain "
                         "method and measure); this result was computed with a displacement-only QOI")
    grid = result.blocks["grid"]
    paths = list(result.images if image_paths is None else image_paths)
    arrays = to_refresults(result, settings, image_paths=[str(p) for p in paths], image_shape=tuple(grid["shape"]),
                           strain=strain, roi_pixels=grid.get("roi_pixels"), requested=requested,
                           preprocess_record=result.blocks.get("preprocess"))   # PREP C8 (lead ruling 153 (d)(2))
    meta = json.loads(str(arrays["meta_json"][()]))
    meta["release"] = release_identity()
    # settings_id: the effective settings, as applied; requested_settings_id: as configured, the id of provenance.json
    # and the run's job key (lead ruling 42 (d))
    meta["provenance"]["requested_settings_id"] = (settings if requested is None else requested).settings_id
    labels = result.blocks.get("labels")
    if labels is not None:                     # what sigma means and the run warnings (S7 review r1, CW-1, CW-2)
        meta["labels"] = {"sigma": labels["sigma"], "warnings": list(labels.get("warnings", ()))}
        if "frame_events" in labels:           # T8-FLAGS item 2 (the lead's answer of 12 Nov 09:33)
            meta["labels"]["frame_events"] = list(labels["frame_events"])
    # T8-FLAGS item 2 (D-166, D-167e): the register of the flag bits and each frame's marks
    meta[FIELD] = analysis_profile(result)     # T8-FLAGS item 7: the one reader of the analysis profile
    meta["flag_register"] = flag_words.table()
    meta["marks"] = marks_meta.block(arrays["flags"], arrays["valid"], arrays["frame_index"])
    if "acceptance" in result.blocks:          # the rule the run applied, never only the configured one (ruling 13)
        meta["acceptance"] = result.blocks["acceptance"]
        meta["acceptance_statement"] = _acceptance(meta)
    if compat.switches_on(settings):           # track X (KR-140): the profile and the switches on
        meta["compat"] = compat.block(settings)
    if "noise_source" in result.blocks:        # kdic-noise-source/1: the run's noise source (lead ruling 139 (b))
        meta["noise_source"] = result.blocks["noise_source"]
    if "seeding" in result.blocks:             # kdic-seeding/1: one document per given seed position (148 (b)(5))
        meta["seeding"] = result.blocks["seeding"]
    if "neighbour_rho" in result.blocks:       # kdic-neighbour-rho/1: KR-223 (b)'s predicted lag-1 rho (T7-21 B4d)
        meta["neighbour_rho"] = result.blocks["neighbour_rho"]
    state = _folder_state(result) if scope_state is None else scope_state
    scope = None if state is None else output_scope(state)
    if scope is not None:                      # KR-225 (b): only with a matching record (unit SCOPE-LINE)
        meta["scope"] = scope
    return {**arrays, "meta_json": np.array(json.dumps(meta, sort_keys=True, ensure_ascii=False))}


def _acceptance(meta: dict) -> str:
    """The applied rule with status and basis and, where the configured acceptance (meta.parameters.requested)
    differs, the configured value, its origin and the difference (lead rulings 13 and 25 (i))."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", GPGRuleWarning)
        requested = AnalysisSettings.from_dict(meta["parameters"]["requested"])
    origin = requested.origin("acceptance")
    return applied(meta["acceptance"], requested.acceptance.describe(), DEFAULT_MARK if origin == "default" else origin)


def _meta(arrays: Mapping[str, np.ndarray]) -> dict:
    meta = json.loads(str(np.asarray(arrays["meta_json"])[()]))
    if "release" not in meta:
        raise ValueError("not a K-DIC Lab Release result (meta_json has no release block)")
    return meta


def _stamp(meta: dict) -> dict[str, str]:
    rel = meta["release"]
    out = {"label": rel["label"], "release": rel["name"], "version": rel["version"],
           "code_identity": meta["code"]["code_identity"], "settings_id": meta["provenance"]["settings_id"],
           "verification": rel["verification"], "schema": meta["schema"]}
    if "scope" in meta:                        # unit SCOPE-LINE: the run's scope state
        out["scope"] = meta["scope"]["text"]
    if "requested_settings_id" in meta["provenance"]:
        out["requested_settings_id"] = meta["provenance"]["requested_settings_id"]
    if "labels" in meta:
        out.update(sigma=meta["labels"]["sigma"], warnings=json.dumps(meta["labels"]["warnings"], ensure_ascii=False))
    if "acceptance" in meta:
        out["acceptance"] = _acceptance(meta)
    if "compat" in meta:                       # track X (KR-140)
        out["compat"] = json.dumps(meta["compat"], sort_keys=True)
    if FIELD in meta:                          # T8-FLAGS item 7: "analysis_profile", never the bare "profile"
        out[FIELD] = meta[FIELD]
    if "marks" in meta:                        # T8-FLAGS item 2: the register and the per-frame marks (HDF5, MAT)
        out["flag_register"] = json.dumps(meta["flag_register"], ensure_ascii=False)
        out["marks"] = json.dumps(meta["marks"]["per_frame"], ensure_ascii=False)
    # RQ6 (D-166c): the unit displacement is stated in, with the scale and its source, or "px (no image scale ...)"
    out["displacement_unit"], out["displacement"] = displacement_statement(meta["parameters"]["effective"].get("scale"))
    return out


def _mm(arrays: Mapping[str, np.ndarray], meta: dict) -> dict[str, np.ndarray]:
    return mm_columns(arrays, meta["parameters"]["effective"].get("scale"))    # one owner: kdic.post.units (RQ6)


# ------------------------------------------------------------------ writing
def _check_target(path, fmt: str) -> Path:
    if fmt not in FORMATS:
        raise ValueError(f"unknown export format {fmt!r}; formats: {FORMATS}")
    path = Path(path)
    if path.suffix.lower() not in EXTENSIONS[fmt]:
        raise ValueError(f"a {fmt} file needs the extension {' or '.join(EXTENSIONS[fmt])}, got {path.name!r}")
    if path.exists():
        raise FileExistsError(f"{path} exists; result files are never rewritten")
    return path


def write_arrays(arrays: Mapping[str, np.ndarray], path, fmt: str) -> Path:
    """Write a canonical array set (from `result_arrays` or a run folder's NPZ) as a new `fmt` file."""
    path = _check_target(path, fmt)
    meta = _meta(arrays)
    if fmt == "npz":
        return save_npz(path, arrays)
    if fmt in MAT_VERSIONS:
        from kdic.io import mat  # noqa: PLC0415
        return mat.write_mat_derived(path, arrays, _stamp(meta), _mm(arrays, meta), version=MAT_VERSIONS[fmt])
    if fmt == "h5":
        mm = _mm(arrays, meta)
        from kdic.io import h5io  # noqa: PLC0415  (h5py loads only for an HDF5 file: STARTUP, ruling 72 (i))
        return h5io.write_h5(path, arrays, attrs=_stamp(meta), units={k: UNITS.get(k, "1") for k in arrays},
                             groups={"mm": mm} if mm else None)
    return _write_csv(path, arrays, meta)


def export_result(result: DisplacementResult, path, fmt: str, *, strain=None, image_paths=None,
                  scope_state=None) -> Path:
    """Write `result` to the new file `path` in `fmt` (one of FORMATS) and return its path.

    strain: an optional `kdic.result.StrainResult` (its gradients and strains become columns); image_paths: the full
    paths of the result's images (the NPZ `images` array; default: the names the result holds); scope_state: as
    `result_arrays`. Raises FileExistsError for an existing file and ValueError for an unknown format.
    """
    _check_target(path, fmt)
    return write_arrays(result_arrays(result, strain=strain, image_paths=image_paths, scope_state=scope_state), path,
                        fmt)


def _texts(a: np.ndarray, name: str) -> list[str]:
    flat = np.asarray(a).ravel()
    if name == "valid":
        return ["1" if b else "0" for b in flat.tolist()]
    if flat.dtype.kind == "f":
        return [repr(v) for v in flat.tolist()]
    return [str(v) for v in flat.tolist()]


def _write_csv(path: Path, arrays: Mapping[str, np.ndarray], meta: dict) -> Path:
    n_f, n_p = int(np.asarray(arrays["frame_index"]).size), int(np.asarray(arrays["x"]).size)
    names = [n for n in CSV_ORDER if n in arrays]
    mm = _mm(arrays, meta)                     # with a scale: the mm columns first, px beside (RQ6, D-166c)
    head = ["frame", "point"] + list(mm) + [column(n) for n in names] + ["status_name", "marks"]
    cols = [_texts(np.repeat(arrays["frame_index"], n_p), "frame"), _texts(np.tile(np.arange(n_p), n_f), "point")]
    for name, a in mm.items():
        cols.append(_texts(np.tile(a, n_f) if a.ndim == 1 else a, name))
    for n in names:
        a = np.asarray(arrays[n])
        cols.append(_texts(np.tile(a, n_f) if a.ndim == 1 else a, n))
    cols.append([_NAMES.get(int(s), str(s)) for s in np.asarray(arrays["status"]).ravel().tolist()])
    cols.append([marks_meta.point_marks(v) for v in np.asarray(arrays["flags"]).ravel().tolist()])  # T8-FLAGS
    stamp = _stamp(meta)
    if "scope" in stamp:                       # one line: a second one would be read back as a row
        stamp["scope"] = " ".join(stamp["scope"].splitlines())
    units = "; ".join(f"{column(n)}={UNITS.get(n, '1')}" for n in names)
    lines = ["# K-DIC result table: the kdic-refresults/2 arrays, one row per frame and point (frame-major)",
             *(f"# {k}: {stamp[k]}" for k in ("release", "label", "scope", "version", "code_identity", "settings_id",
                                              "requested_settings_id", "verification", "sigma", "acceptance", "compat",
                                              "displacement", FIELD)
               if k in stamp),
             *(f"# warning: {w}" for w in meta.get("labels", {}).get("warnings", ())),
             *(marks_meta.csv_lines(meta["marks"]) if "marks" in meta else ()),
             f"# units: {units}" + ("; *_mm=mm; cov_uv_mm2=mm^2 (derived from the scale)" if mm else ""),
             *(f"# {k}: {json.dumps(np.asarray(arrays[k]).tolist(), ensure_ascii=False)}" for k in _HEADER_ARRAYS
               if k in arrays),
             f"# meta_json: {json.dumps(str(np.asarray(arrays['meta_json'])[()]), ensure_ascii=False)}"]
    with open(path, "x", encoding="utf-8", newline="") as fh:
        fh.write("\n".join(lines) + "\n")
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(head)
        writer.writerows(zip(*cols))
    return path


# ------------------------------------------------------------------ reading
def _read_csv(path: Path) -> dict[str, np.ndarray]:
    header: dict[str, str] = {}
    with open(path, encoding="utf-8", newline="") as fh:
        text = fh.read().split("\n")
    body = [ln for ln in text if ln and not ln.startswith("#")]
    for ln in text:
        if ln.startswith("# ") and ": " in ln:
            key, value = ln[2:].split(": ", 1)
            header[key] = value
    rows = list(csv.reader(body))
    head, rows = rows[0], rows[1:]
    out: dict[str, np.ndarray] = {}
    for k in _HEADER_ARRAYS:
        if k in header:
            values = json.loads(header[k])
            out[k] = np.array(values, dtype=_INT_DTYPES.get(k, np.float64)) if k not in ("images", "image_sha256") \
                else np.array(values)
    n_f = out["frame_index"].size
    n_p = len(rows) // n_f if n_f else 0
    if n_p < 1 or n_p * n_f != len(rows):
        raise ValueError(f"{path.name}: {len(rows)} rows do not make {n_f} frames of equal point count")
    cols = list(zip(*rows))
    for i, col_name in enumerate(head):
        name = _ARRAY_OF.get(col_name)
        if name is None:
            continue                                  # frame, point, status_name and the derived mm columns
        vals = cols[i][:n_p] if name in ("x", "y") else cols[i]
        if name == "valid":
            arr = np.array(vals, dtype=np.int8).astype(bool)
        elif name in _INT_DTYPES:
            arr = np.array(vals, dtype=np.int64).astype(_INT_DTYPES[name])
        else:
            arr = np.array(vals, dtype=np.float64)
        out[name] = arr if name in ("x", "y") else arr.reshape(n_f, n_p)
    out["meta_json"] = np.array(json.loads(header["meta_json"]))
    return out


def load_result(path) -> dict[str, np.ndarray]:
    """Read a file written by `export_result` (CSV, NPZ or HDF5, by its extension) back into named arrays; the round
    trip is bit-exact (test C7)."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext in EXTENSIONS["npz"]:
        return load_npz(path)
    if ext in EXTENSIONS["h5"]:
        from kdic.io import h5io  # noqa: PLC0415  (as in write_arrays)
        return h5io.read_h5(path)
    if ext in EXTENSIONS["csv"]:
        return _read_csv(path)
    if ext in EXTENSIONS["mat"]:
        from kdic.io import mat  # noqa: PLC0415
        return mat.read_mat(path)
    raise ValueError(f"unknown result file extension {ext!r}; known: .csv, .npz, .h5, .hdf5, .mat")
