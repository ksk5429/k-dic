"""The robust fields of a run as files: fields.npz, fields.csv, fields.json and a manifest (RQ6; D-166 to D-166e).

Provenance: written by the TRAIN8 RQ6 builder from D-166 (flags travel into every export), D-166c (displacement in
mm, px beside, the unit named in headers and metadata), KR-110 and S7's export conventions (`io.export`: one row per
frame and point, floats by repr, comment lines for the label and the units; `io.schema.save_npz`, deterministic); no
third-party code.

`field_arrays` is the one array set of both files. Names carry their unit: `u_mm`, `v_mm` (only with an image
scale) and `u_px`, `v_px` are the MEASURED displacement, NaN at a failed point (KR-024), an OUTLIER's value
included, with its mark in `post_flags`. `u_fill_*`, `v_fill_*` hold the optional display fill and are NaN
everywhere except at INTERPOLATED points, so no column mixes measured and filled values. Strain arrays have no
unit; `strain_gain_*` is in 1/px. The CSV starts with the mm columns when the run has a scale, repeats the unit in
its `# displacement:` line, and names every set bit of a row in `post_flag_names`.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from kdic.io import marks_meta
from kdic.metrology.strain_robust import SIGMAS
from kdic.post.quality import PostFlag
from kdic.post.units import factors
from kdic.status import Status

FILES = {"npz": "fields.npz", "csv": "fields.csv"}
DOCUMENT, MANIFEST = "fields.json", "manifest.json"
_STRAIN = (("dudx", "dudx"), ("dudy", "dudy"), ("dvdx", "dvdx"), ("dvdy", "dvdy"), ("exx", "exx"), ("eyy", "eyy"),
           ("exy", "exy"), ("status", "strain_status"), ("n_used", "strain_n_used"), ("gain_x", "strain_gain_x"),
           ("gain_y", "strain_gain_y"), ("factor_x", "strain_factor_x"), ("factor_y", "strain_factor_y"),
           ("vsg_x_px", "vsg_x_px"), ("vsg_y_px", "vsg_y_px")) + tuple((s, s) for s in SIGMAS)
_INT = {"status": np.int8, "flags": np.uint16, "post_flags": np.uint16, "strain_status": np.int8,
        "strain_n_used": np.int16}
_NAMES = {int(s): s.name for s in Status}


def unit_of(name: str) -> str:
    if name.endswith("_mm"):
        return "mm"
    if name.endswith("_px"):
        return "px"
    if name.startswith("strain_gain"):
        return "1/px"
    return {"status": "Status code", "flags": "Flag bits", "post_flags": "PostFlag bits",
            "strain_status": "strain status code", "strain_n_used": "count", "frame_index": "image index",
            "images": "name", "image_sha256": "sha256"}.get(name, "1")


def field_arrays(result, settings, fields) -> dict[str, np.ndarray]:
    """The arrays of the robust fields, in column order: mm first when the run has an image scale, then px, the
    statuses and flags, the quality, the strain and the display fill. Per frame and point (F, P); x, y are (P,)."""
    f = factors(settings.scale)
    out: dict[str, np.ndarray] = {}

    def lengths(pairs, axis_of) -> None:
        if f is not None:
            out.update({f"{n}_mm": np.asarray(a, float) / f[axis_of(n)] for n, a in pairs})
        out.update({f"{n}_px": np.asarray(a, float) for n, a in pairs})

    measured = [("x", result.x), ("y", result.y), ("u", result.u), ("v", result.v)]
    if result.sigma_u is not None and result.sigma_v is not None:
        measured += [("sigma_u", result.sigma_u), ("sigma_v", result.sigma_v)]
    lengths(measured, lambda n: 0 if n in ("x", "u", "sigma_u") else 1)
    flags = np.zeros(np.shape(result.status), np.uint16) if result.flags is None else result.flags
    out.update(status=np.asarray(result.status, np.int8), flags=np.asarray(flags, np.uint16),
               post_flags=np.asarray(fields.post_flags, np.uint16),
               quality_weight=np.asarray(fields.quality.weight, float),
               outlier_ratio=np.asarray(fields.outliers.ratio, float))
    if fields.strain is not None:
        for key, name in _STRAIN:
            if key in fields.strain:
                out[name] = np.asarray(fields.strain[key], _INT.get(name, float))
    if fields.fill is not None:
        fill = [("u_fill", fields.fill["u_fill"]), ("v_fill", fields.fill["v_fill"])]
        if f is not None:
            out.update({f"{n}_mm": np.asarray(a, float) / f[0 if n == "u_fill" else 1] for n, a in fill})
        out.update({f"{n}_px": np.asarray(a, float) for n, a in fill})
        out["fill_factor"] = np.asarray(fields.fill["fill_factor"], float)
    return out


def flag_names(value: int) -> str:
    """The set bits of a post_flags value by name, joined with "|" ("" for 0)."""
    return "|".join(f.name for f in PostFlag if int(value) & int(f))


def document(result, settings, fields, arrays, run) -> dict:
    from kdic.release import release_identity  # noqa: PLC0415
    shape = lambda a: ["P"] if a.ndim == 1 else ["F", "P"]  # noqa: E731
    return {**fields.document, "release": release_identity(), "run": run, "settings_id": settings.settings_id,
            "frames": [int(i) for i in result.frame_index], "images": list(result.images),
            "arrays": {k: {"dtype": a.dtype.str, "shape": shape(a), "unit": unit_of(k)} for k, a in arrays.items()},
            "columns": ("u_mm, v_mm, u_px, v_px: the measured displacement (NaN at a failed point; an OUTLIER's value "
                        "is kept and marked in post_flags); u_fill_*, v_fill_*: the display fill, NaN except at "
                        "INTERPOLATED points, never a measurement")}


def _texts(a: np.ndarray, n_f: int) -> list[str]:
    a = np.asarray(a)
    flat = (np.tile(a, n_f) if a.ndim == 1 else a).ravel()
    return [repr(v) for v in flat.tolist()] if flat.dtype.kind == "f" else [str(v) for v in flat.tolist()]


def _valid(result) -> np.ndarray:
    """KR-024's valid points (status CONVERGED and finite u, v), the base of the marks lines."""
    return (np.asarray(result.status) == int(Status.CONVERGED)) & np.isfinite(result.u) & np.isfinite(result.v)


def _write_csv(path: Path, result, arrays: dict, doc: dict) -> None:
    n_f, n_p = int(result.n_frames), int(result.n_points)
    head = ["frame", "point"]
    cols = [[str(int(i)) for i in np.repeat(result.frame_index, n_p)], [str(p) for p in np.tile(np.arange(n_p), n_f)]]
    for name, a in arrays.items():
        head.append(name)
        cols.append(_texts(a, n_f))
        if name == "status":
            head.append("status_name")
            cols.append([_NAMES.get(int(s), str(s)) for s in np.asarray(a).ravel().tolist()])
        if name == "flags":                     # T8-FLAGS item 2: the record's bits by name, as post_flags'
            head.append("flag_names")
            cols.append([marks_meta.record_flag_names(v) for v in np.asarray(a).ravel().tolist()])
        if name == "post_flags":
            head.append("post_flag_names")
            cols.append([flag_names(v) for v in np.asarray(a).ravel().tolist()])
    strain, fill = doc["strain"], doc["fill"]
    lines = [f"# K-DIC robust fields table ({doc['schema']}): one row per frame and point (frame-major)",
             f"# label: {doc['release']['label']}", f"# code_identity: {doc['release']['code_identity']}",
             f"# settings_id: {doc['settings_id']}", f"# statement: {doc['statement']}",
             f"# displacement: {doc['displacement']['statement']}",
             "# strain: " + (f"{strain['label']}; {strain['unit']}" if strain["state"] == "computed"
                             else f"not computed: {strain['reason']}")
             + "".join(f"; image {w['frame']} fitted on a {w['window_points']} x {w['window_points']} node window "
                       "(STRAIN_INCOMPLETE)" for w in strain.get("widened") or ()),
             f"# outliers: {doc['outliers']['statement']}",
             "# fill: " + (fill["statement"] if fill["state"] == "computed" else fill["state"]),
             "# post_flags: " + json.dumps(doc["post_flag_bits"], sort_keys=True),
             "# flags: " + json.dumps(doc["flag_bits"], sort_keys=True),
             *marks_meta.csv_lines(marks_meta.block(result.flags if result.flags is not None
                                                    else np.zeros(np.shape(result.status), np.uint16),
                                                    _valid(result), result.frame_index)),
             "# units: " + "; ".join(f"{k}={unit_of(k)}" for k in arrays)]
    with open(path, "x", encoding="utf-8", newline="") as fh:
        fh.write("\n".join(lines) + "\n")
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(head)
        writer.writerows(zip(*cols))


def write_fields(folder, result, settings, fields, *, run: dict | None = None, formats=("npz", "csv"),
                 map_frames=None) -> Path:
    """Write the robust fields of `result` into the new or empty folder `folder`: the asked files of FILES,
    fields.json and manifest.json (written last). `map_frames`: result frames (0-based) to draw as
    fields_f<image index>.png (`post.robust_maps`); None draws none. Raises ValueError for an unknown format or a
    folder in use."""
    from kdic.io.runstore import sha256_file  # noqa: PLC0415
    from kdic.io.schema import save_npz  # noqa: PLC0415
    unknown = [f for f in formats if f not in FILES]
    if unknown or not formats:
        raise ValueError(f"unknown fields format(s) {unknown}; formats: {tuple(FILES)}")
    folder = Path(folder)
    if folder.exists() and any(folder.iterdir()):
        raise ValueError(f"{folder} exists and is not empty; results are never rewritten")
    arrays = field_arrays(result, settings, fields)
    doc = document(result, settings, fields, arrays, run)
    text = json.dumps(doc, indent=1, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    folder.mkdir(parents=True, exist_ok=True)
    if "npz" in formats:
        save_npz(folder / FILES["npz"], {**arrays, "frame_index": np.asarray(result.frame_index, np.int64),
                                         "images": np.array(result.images),
                                         "image_sha256": np.array(result.image_sha256),
                                         "meta_json": np.array(text)})
    if "csv" in formats:
        _write_csv(folder / FILES["csv"], result, arrays, doc)
    (folder / DOCUMENT).write_text(text, encoding="utf-8", newline="\n")
    if map_frames is not None:
        from kdic.post.robust_maps import write_maps  # noqa: PLC0415  (matplotlib loads only for a map)
        write_maps(folder, result, settings, fields, frames=map_frames,
                   footer=[f"{doc['release']['name']} | {doc['release']['label']}",
                           f"displacement: {doc['displacement']['statement']}", doc["statement"]])
    files = {p.name: sha256_file(p) for p in sorted(folder.iterdir()) if p.is_file()}
    (folder / MANIFEST).write_text(json.dumps({"files": files}, indent=1, sort_keys=True) + "\n", encoding="utf-8",
                                   newline="\n")
    return folder
