"""`kdic-refresults/2` writer, validator and array digest (ARCH 4.7; KR-115, KR-102).

Provenance: written from validation/contracts/RESULTS_SCHEMA_v2.md and refresults_v2.schema.json, read as
specification (the contract is tested against the golden files as data, never imported; ARCH 2.1 rule 1).
No third-party code.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import platform
import re
import zipfile
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from kdic.conventions import QUADRATIC_NOTE, convention_block
from kdic.status import Status, flag_bits, status_codes

SCHEMA = "kdic-refresults/2"
DIGEST_VERSION = "kdic-result-digest/1"
_DT = {"f8": np.dtype(np.float64), "i8": np.dtype(np.int64), "i2": np.dtype(np.int16), "u2": np.dtype(np.uint16),
       "b1": np.dtype(np.bool_), "i1": np.dtype(np.int8)}
_LENS_FP = tuple(f"{n}_lens" for n in ("u", "v", "dudx", "dudy", "dvdx", "dvdy", "sf_dudx", "sf_dudy", "sf_dvdx",
                                       "sf_dvdy", "sigma_u", "sigma_v", "cov_uv"))
_FP = ("u", "v", "dudx", "dudy", "dvdx", "dvdy", "sf_dudx", "sf_dudy", "sf_dvdx", "sf_dvdy", "corr", "zncc",
       "sigma_u", "sigma_v", "cov_uv", "sigma_native", "native_exx", "native_eyy", "native_exy", "znssd_ratio",
       "residual_norm", *_LENS_FP)                # the last two: amendment rsv2-a1 (lead ruling 53 1.8 (c))
ARRAYS: dict[str, tuple[str, str, str]] = {      # name -> (required, dtype, shape symbols)
    "x": ("always", "f8", "P"), "y": ("always", "f8", "P"), "images": ("always", "U", "N"),
    "image_sha256": ("always", "U", "N"), "frame_index": ("always", "i8", "F"),
    "pair_ref_index": ("always", "i8", "F"), "valid": ("always", "b1", "FP"), "status": ("optional", "i2", "FP"),
    "iterations": ("optional", "i2", "FP"), "flags": ("optional", "u2", "FP"), "frame_time": ("optional", "f8", "N"),
    "meta_json": ("always", "U", ""), "stencil_x": ("optional", "i1", "FP"), "stencil_y": ("optional", "i1", "FP"),
    "c_zero": ("optional", "b1", "FP"), "x_lens": ("optional", "f8", "P"), "y_lens": ("optional", "f8", "P"),
    **{k: ("always" if k in ("u", "v", "corr") else "if_strain" if k in ("dudx", "dudy", "dvdx", "dvdy")
           else "optional", "f8", "FP") for k in _FP},
}
REQUIRED = tuple(k for k, spec in ARRAYS.items() if spec[0] == "always")
GROUPS = {"gradient": ("dudx", "dudy", "dvdx", "dvdy"), "sf_gradient": ("sf_dudx", "sf_dudy", "sf_dvdx", "sf_dvdy"),
          "sigma": ("sigma_u", "sigma_v", "cov_uv"), "native_strain": ("native_exx", "native_eyy", "native_exy"),
          "stencil": ("stencil_x", "stencil_y"), "lens": ("x_lens", "y_lens", "u_lens", "v_lens"),
          "gradient_lens": ("dudx_lens", "dudy_lens", "dvdx_lens", "dvdy_lens"),
          "sf_gradient_lens": ("sf_dudx_lens", "sf_dudy_lens", "sf_dvdx_lens", "sf_dvdy_lens"),
          "sigma_lens": ("sigma_u_lens", "sigma_v_lens", "cov_uv_lens")}
LENS_COUNTERPARTS = {"gradient_lens": "gradient", "sf_gradient_lens": "sf_gradient", "sigma_lens": "sigma"}  # rule 7
RESIDUAL_NORM_DEFINITION = (      # D-190a (unit T9-RESID): the sum of squares over N - p, not the plain mean over N
    "KR-217: the residual RMS of the matched subset normalised by sqrt(2) sigma_I (KR-081), dimensionless, per point "
    "and frame; about 1 when only image noise is left; the sum of squared residuals is divided by the used pixels "
    "minus the fitted quantities (the warp terms of the shape function, the mean and the gain: 8 affine, 14 "
    "quadratic); lower at sub-pixel shifts by the interpolation smoothing (by about 9 % at half a pixel in both "
    "axes with the degree-5 interpolant); NaN where the point holds no value")
META_REQUIRED = ("schema", "code", "preset", "convention", "validity_rule", "corr_definition", "zncc_definition",
                 "strain", "gpg_6_2", "parameters", "inputs", "runtime", "provenance")
_THREAD_VARS = ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
_SHA256 = re.compile(r"[0-9a-f]{64}")


def _meta(arrays: Mapping[str, np.ndarray]) -> dict:
    return json.loads(str(arrays["meta_json"][()]))


def _check_arrays(arrays: Mapping[str, np.ndarray], errors: list[str]) -> dict[str, int]:
    errors += [f"unknown array {k!r}" for k in sorted(set(arrays) - set(ARRAYS))]
    errors += [f"missing required array {k!r}" for k in REQUIRED if k not in arrays]
    dims = {"N": len(arrays["images"]) if "images" in arrays else 0,
            "F": len(arrays["frame_index"]) if "frame_index" in arrays else 0,
            "P": len(arrays["x"]) if "x" in arrays else 0}
    errors += [f"{d} must be at least 1" for d, n in dims.items() if n < 1]
    for name, (_, dt, shape) in ARRAYS.items():
        if name not in arrays:
            continue
        a = np.asarray(arrays[name])
        ok = a.dtype.kind == "U" if dt == "U" else a.dtype == _DT[dt]
        if not ok:
            errors.append(f"array {name!r} has dtype {a.dtype}, expected {dt}")
        want = tuple(dims[s] for s in shape)
        if a.shape != want:
            errors.append(f"array {name!r} has shape {a.shape}, expected {want} ({shape or 'scalar'})")
    for group, names in GROUPS.items():
        present = [n for n in names if n in arrays]
        if present and len(present) != len(names):
            errors.append(f"group {group} is incomplete: has {present}, needs {list(names)}")
    lens = GROUPS["lens"][0] in arrays
    for group, measured in LENS_COUNTERPARTS.items():            # section 2.1 rule 7
        has, base = GROUPS[group][0] in arrays, GROUPS[measured][0] in arrays
        if has != (lens and base):
            errors.append(f"group {group} is present exactly when the lens group and the {measured} group are "
                          f"(rule 7): lens {lens}, {measured} {base}, {group} {has}")
    return dims


def _check_amendment(arrays: Mapping[str, np.ndarray], meta: dict, valid: np.ndarray, errors: list[str]) -> None:
    """Section 2.1 rules 2 and 5 for the keys of the amendment rsv2-a1 (lead ruling 53 1.8 (c))."""
    for name in ("stencil_x", "stencil_y"):
        if name not in arrays:
            continue
        if np.any(np.asarray(arrays[name])[~valid] != 0):
            errors.append(f"array {name!r} is not 0 where valid is False")
        codes = set(map(str, meta.get("stencil_codes") or {}))
        unmapped = sorted({str(int(v)) for v in np.unique(arrays[name])} - codes)
        if unmapped:
            errors.append(f"meta.stencil_codes does not map {name} values {unmapped}")
    if "stencil_x" in arrays and meta.get("strain") is None:
        errors.append("the stencil pair needs strain: meta.strain is null")
    if "c_zero" in arrays and np.any(np.asarray(arrays["c_zero"]) & valid):
        errors.append("array 'c_zero' is True where valid is True (a C == 0 node is never valid)")
    if not all(np.all(np.isfinite(arrays[k])) for k in ("x_lens", "y_lens") if k in arrays):
        errors.append("x_lens or y_lens is not finite")
    if not all(np.all(np.isfinite(np.asarray(arrays[k])[valid])) for k in ("u_lens", "v_lens") if k in arrays):
        errors.append("u_lens or v_lens is not finite where valid is True")


def _check_values(arrays: Mapping[str, np.ndarray], meta: dict, dims: dict[str, int], errors: list[str]) -> None:
    if not (np.all(np.isfinite(arrays["x"])) and np.all(np.isfinite(arrays["y"]))):
        errors.append("x or y is not finite (section 2: reference coordinates are finite)")
    bad_hash = [h for h in np.asarray(arrays["image_sha256"]).tolist() if not _SHA256.fullmatch(h)]
    if bad_hash:
        errors.append(f"image_sha256 entries {bad_hash} are not 64 lower-case hex characters (section 2)")
    fi, pr = np.asarray(arrays["frame_index"]), np.asarray(arrays["pair_ref_index"])
    if np.any(fi < 0) or np.any(fi >= dims["N"]):
        errors.append("frame_index outside 0 <= value < N")
    if np.any(pr < 0) or np.any(pr > fi):
        errors.append("pair_ref_index outside 0 <= value <= frame_index")
    valid = np.asarray(arrays["valid"], dtype=bool)
    for name in _FP:
        if name in arrays and not np.all(np.isnan(np.asarray(arrays[name])[~valid])):
            errors.append(f"array {name!r} is not NaN where valid is False")
    if not (np.all(np.isfinite(arrays["u"][valid])) and np.all(np.isfinite(arrays["v"][valid]))):
        errors.append("u or v is not finite where valid is True")
    listed = [(i.get("path"), i.get("sha256")) for i in meta.get("inputs", {}).get("images", [])]
    if listed != list(zip(np.asarray(arrays["images"]).tolist(), np.asarray(arrays["image_sha256"]).tolist())):
        errors.append("meta.inputs.images does not list the images and image_sha256 arrays in order")
    if "status" in arrays:
        unmapped = sorted(set(np.unique(arrays["status"]).tolist()) - {int(k) for k in meta.get("status_codes", {})})
        if unmapped:
            errors.append(f"meta.status_codes does not map status values {unmapped}")
    if "flags" in arrays:
        set_bits = int(np.bitwise_or.reduce(np.asarray(arrays["flags"]).ravel(), initial=0))
        unnamed = [i for i in range(16) if set_bits >> i & 1 and str(i) not in meta.get("flag_bits", {})]
        if unnamed:
            errors.append(f"meta.flag_bits does not name the set bit indices {unnamed}")
    for arr, key in (("sigma_u", "sigma_definition"), ("sigma_native", "sigma_native_definition"),
                     ("residual_norm", "residual_norm_definition"), ("x_lens", "lens_frame")):
        if arr in arrays and not meta.get(key):
            errors.append(f"array {arr!r} needs meta.{key}")
    _check_amendment(arrays, meta, valid, errors)


def validate(arrays: Mapping[str, np.ndarray]) -> list[str]:
    """RESULTS_SCHEMA_v2.md checks; [] = valid.

    Section 2: array names, dtypes, shapes, groups, finite x and y, image_sha256 as 64 lower-case hex. Section 2.1:
    rules 1-7 (with the amendment rsv2-a1's keys). Section 3: the required blocks and the schema name. Section 4:
    the convention block. The content of the other meta blocks is checked by refresults_v2.schema.json
    (test_schema_golden.py), not here.
    """
    errors: list[str] = []
    dims = _check_arrays(arrays, errors)
    if "meta_json" not in arrays:
        return errors
    try:
        meta = _meta(arrays)
    except (json.JSONDecodeError, TypeError) as exc:
        return errors + [f"meta_json is not JSON: {exc}"]
    errors += [f"meta_json lacks block {k!r}" for k in META_REQUIRED if k not in meta]
    if meta.get("schema") != SCHEMA:
        errors.append(f"meta.schema is {meta.get('schema')!r}, expected {SCHEMA!r}")
    if meta.get("convention") != convention_block():
        errors.append("meta.convention differs from the contract convention block")
    has_gradient = all(k in arrays for k in GROUPS["gradient"])
    if (meta.get("strain") is not None) != has_gradient:
        errors.append("gradient arrays are required exactly when meta.strain is not null")
    if not any(e.startswith(("missing", "array")) for e in errors):
        _check_values(arrays, meta, dims, errors)
    return errors


def _float_fp(src: np.ndarray | None, valid: np.ndarray) -> np.ndarray | None:
    if src is None:
        return None
    out = np.array(src, dtype=np.float64, copy=True)
    out[~valid] = np.nan
    return out


OPERATOR_WEIGHTS = {        # meta.strain.operator.weights of K-DIC's own strain methods (lane KDIC-WRITERS item (2))
    "CD": ("central differences: -1/(2 step) and +1/(2 step) on the two neighbours along each axis; forward or "
           "backward differences (-1/step, +1/step) where one neighbour is missing, flagged REDUCED_WINDOW (KR-075)"),
    "PLS": ("uniform: unweighted least squares of a total-degree polynomial over the window's valid nodes "
            "4-connected to the centre; fewer than the full window flagged REDUCED_WINDOW (KR-075)"),
    "FE_triangle": ("mean of the constant gradients of the used linear triangles that have the point as a vertex "
                    "(six of equal area at an interior point, so the area-weighted mean; fewer flagged "
                    "REDUCED_WINDOW), cells split along the fixed diagonal (i, j)-(i + 1, j + 1) (D-99c)"),
}
_SF_DEGREE = {"affine6": 1, "quadratic12": 2}                  # the shape function's polynomial degree


def _operator(settings) -> dict:
    """meta.strain.operator (amendment rsv2-a1; lead rulings 25 (c) L-05 (a), 130 (c)(1)) of K-DIC's strain method,
    from K-DIC's own definitions: WG the subset shape function's gradient (metrology/strain.py), CD +-1 node, PLS a
    total-degree fit over the (2m + 1)^2-node window, FE_triangle linear triangles over 3 x 3 nodes (strain_fe.py)."""
    method, step = settings.qoi.strain_method, settings.points.spacing
    if method.kind == "WG":
        sub = settings.subset
        window = {"shape": sub.shape, "size_points": None, "size_px": [sub.size, sub.size]}
        if sub.shape == "circle":
            window["radius_convention"] = ("the theory disc of radius S/2 px about the subset centre (core/weights.py, "
                                           "kdic.theory.windows 'disc')")
        return {"method": "subset_shape_function", "degree": _SF_DEGREE[settings.shape_function.family],
                "window": window, "weights": sub.weighting}
    n = 3 if method.kind in ("CD", "FE_triangle") else settings.qoi.effective_window
    window = {"shape": "triangle" if method.kind == "FE_triangle" else "square", "size_points": [n, n],
              "size_px": [(n - 1) * step, (n - 1) * step]}
    kind = {"CD": "finite_difference", "PLS": "polynomial_fit", "FE_triangle": "finite_element"}[method.kind]
    degree = {"CD": None, "PLS": method.order, "FE_triangle": 1}[method.kind]
    return {"method": kind, "degree": degree, "window": window, "weights": OPERATOR_WEIGHTS[method.kind]}


def _strain_block(settings, strain) -> dict | None:
    if strain is None:
        return None
    w = settings.qoi.effective_window
    step = settings.points.spacing if settings.points.kind != "points" else None
    c3 = strain.gpg_method.startswith("C.3")
    vsg_method = "Eqn 7.3 estimate" if w else "approximately the subset (C.1)"
    if strain.gpg_method.startswith("C.2"):             # FE triangle: no window, KR-071's C.2 form (lead ruling 58 W-k)
        vsg_method = "App. C.2 estimate (Eqn 7.3 with L_window = 3: 2 L_step + L_subset)"
    return {"gpg_method": strain.gpg_method, "native_method_note": f"K-DIC {settings.qoi.strain_method.kind}",
            "window_points": None if w is None else [w, w],
            "window_px": None if w is None or step is None else [(w - 1) * step] * 2,
            "vsg_px": list(strain.vsg_px), "vsg_method": vsg_method,
            "prefilter_displacements": "the strain-window fit itself (App. C.3)" if c3 else "none",
            "postfilter_strains": settings.qoi.postfilter, "native_measure": strain.measure,
            "operator": _operator(settings)}


def _staging(settings, record: Mapping | None, image_shape) -> tuple[tuple[int, int], dict, dict]:
    """The crop offset, `meta.inputs.staging` and `meta.parameters` of a (possibly preprocessed) run (spec 003
    FR-013, FR-022, FR-033; contract §7): x, y and `requested` in full-frame pixels (`requested` without the preprocess
    and crop ops), `effective` as analysed, its crop op declaring "analysed" (T093, PREP-W10)."""
    from kdic.image.preprocess_errors import raise_refusals  # noqa: PLC0415
    from kdic.image.preprocess_positions import analysed_refusals, bare, crop_of, requested_settings  # noqa: PLC0415
    from kdic.image.preprocess_record import record_disagreements  # noqa: PLC0415
    bad = record_disagreements(settings, record)
    if bad:
        raise ValueError("refusing to write a file whose preprocessing record and settings disagree: " + "; ".join(bad))
    raise_refusals(analysed_refusals(settings))     # `effective` holds the positions the engine read (T093)
    staged = [op for op in settings.image_filtering if op.kind in ("preprocess", "crop")]
    crop = crop_of(staged)
    x0, y0 = (0, 0) if crop is None else crop[:2]
    original = list(record["original_shape"]) if crop is not None else [int(s) for s in image_shape]
    staging = {"name_map": None, "transforms": [bare(op).describe() for op in staged],  # the image operations
               "crop_offset": [int(x0), int(y0)],
               "original_shape": [int(s) for s in original]}
    requested = requested_settings(settings)       # the member's form: joins again to `effective` (T076)
    return (x0, y0), staging, {"requested": requested.to_dict(), "effective": settings.to_dict()}


def to_refresults(result, settings, *, image_paths: Sequence[str], image_shape: tuple[int, int], strain=None,
                  roi_pixels: int | None = None, timings: Mapping[str, float] | None = None,
                  run_id: str | None = None, requested=None,
                  preprocess_record: Mapping | None = None) -> dict[str, np.ndarray]:
    """The arrays of one kdic-refresults/2 file for a DisplacementResult (and an optional StrainResult).

    settings: the settings the run applied (meta.parameters.effective; the strain, gpg_6_2 and provenance blocks);
    requested: the settings as configured (meta.parameters.requested, as provenance.json's settings.requested; S7 lead
    ruling 25 (i)), None when the run applied them as configured (`settings`); either is written in the member's
    form, as spec 003 writes `requested` (full-frame positions, no preprocess or crop op; T076).
    `preprocess_record` is the `kdic-preprocess/1` record of the series (spec 003): with a crop, x and y are written
    in full-frame pixels (offset added back) and `meta.preprocess` holds the record without its per-image array.
    Raises ValueError when the arrays would fail `validate` (for example a non-finite x or y, or an image_sha256
    that is not 64 lower-case hex): the native writer never hands out a file that breaks the contract.
    """
    from kdic import __version__  # noqa: PLC0415
    from kdic.identity import code_identity  # noqa: PLC0415
    from kdic.image.preprocess_positions import requested_settings  # noqa: PLC0415
    from kdic.image.preprocess_record import results_block  # noqa: PLC0415
    from kdic.io.provenance import lock_sha256  # noqa: PLC0415  (FRZ A11: one rule for both lock fields, KR-113)
    from kdic.report.gpg_tables import gpg_6_2_block  # noqa: PLC0415

    if len(image_paths) != len(result.images):
        raise ValueError("image_paths needs one full path per image of the result")
    (x0, y0), staging, parameters = _staging(settings, preprocess_record, image_shape)
    if requested is not None:                   # as configured (ruling 25 (i)), in the member's form as `_staging`'s
        parameters = {**parameters, "requested": requested_settings(requested).to_dict()}
    valid = (result.status == Status.CONVERGED) & np.isfinite(result.u) & np.isfinite(result.v)
    out: dict[str, np.ndarray | None] = {
        "x": result.x + x0 if x0 else result.x, "y": result.y + y0 if y0 else result.y,
        "images": np.array([str(p) for p in image_paths]),
        "image_sha256": np.array(result.image_sha256), "frame_index": result.frame_index,
        "pair_ref_index": result.pair_ref_index, "valid": valid, "status": result.status.astype(np.int16),
        "iterations": result.iterations.astype(np.int16), "flags": result.flags,
        "corr": None if result.zncc is None else 2.0 * (1.0 - result.zncc),
    }
    for name in ("u", "v", "zncc", "sf_dudx", "sf_dudy", "sf_dvdx", "sf_dvdy", "znssd_ratio", "sigma_u", "sigma_v",
                 "cov_uv"):
        out[name] = getattr(result, name)
    out["residual_norm"] = getattr(result, "residual_norm", None)      # S7b's result field (KR-217; W2b)
    if strain is not None:
        out.update({k: getattr(strain, k) for k in GROUPS["gradient"]})
        out.update({f"native_{k}": getattr(strain, k) for k in ("exx", "eyy", "exy")})
    arrays = {k: (_float_fp(v, valid) if k in _FP else np.array(v)) for k, v in out.items() if v is not None}
    h, w = image_shape
    if roi_pixels is None:
        if settings.roi is not None and settings.roi.kind != "rectangle":
            raise ValueError("roi_pixels is required for a polygon or mask ROI")
        roi_pixels = h * w if settings.roi is None else settings.roi.rect[2] * settings.roi.rect[3]
    t = dict(timings or {})
    meta = {
        "schema": SCHEMA, "preset": "native", "convention": convention_block(),
        "code": {"name": "K-DIC", "version": __version__, "licence": "BSD-3-Clause", "wrapper": None,
                 "executable": None, "executable_sha256": None, "code_identity": code_identity(), "command": []},
        "native_convention_note": QUADRATIC_NOTE, "native_mapping_note": "native writer: no mapping",
        "validity_rule": "status == CONVERGED (0) & finite(u, v)",
        "corr_definition": "ZNSSD of the converged subset = 2 (1 - ZNCC)", "zncc_definition": "1 - ZNSSD/2",
        "status_codes": status_codes(), "flag_bits": flag_bits(),
        "strain": _strain_block(settings, strain), "gpg_6_2": gpg_6_2_block(settings),
        "parameters": parameters,
        "inputs": {"images": [{"path": str(p), "sha256": s} for p, s in zip(image_paths, result.image_sha256)],
                   "roi": {"path": None, "sha256": settings.roi.sha256 if settings.roi else None,
                           "pixels": int(roi_pixels)},
                   "staging": staging},
        "preprocess": results_block(preprocess_record),
        "runtime": {"wall_s": t.get("wall_s"), "compute_s": t.get("compute_s"),
                    "threads": {v: os.environ.get(v, "unset") for v in _THREAD_VARS},
                    "machine": platform.platform(), "env_lock_sha256": lock_sha256(Path(__file__).resolve().parents[1])},
        "provenance": {"harness_commit": None, "dataset_id": None, "row_id": None,
                       "settings_id": settings.settings_id, "run_id": run_id},
    }
    if "sigma_u" in arrays:
        meta["sigma_definition"] = "predicted per-point standard deviation (KR-080), px; cov_uv in px^2"
    if "residual_norm" in arrays:
        meta["residual_norm_definition"] = RESIDUAL_NORM_DEFINITION
    arrays["meta_json"] = np.array(json.dumps(meta, sort_keys=True, ensure_ascii=False))
    errors = validate(arrays)
    if errors:
        raise ValueError("refusing to write a file that breaks kdic-refresults/2: " + "; ".join(errors))
    return arrays


def save_npz(path: str | Path, arrays: Mapping[str, np.ndarray]) -> Path:
    """Deterministic .npz: sorted members, zip date 1980-01-01, deflate (RESULTS_SCHEMA_v2.md section 7)."""
    path = Path(path)
    with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in sorted(arrays):
            buf = io.BytesIO()
            np.lib.format.write_array(buf, np.asanyarray(arrays[name]), allow_pickle=False)
            info = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(info, buf.getvalue())
    return path


def load_npz(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(Path(path), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def result_digest(arrays: Mapping[str, np.ndarray]) -> str:
    """kdic-result-digest/1 (RESULTS_SCHEMA_v2.md section 6): skips meta_json and images; one NaN pattern."""
    h = hashlib.sha256()
    for name in sorted(arrays):
        if name in ("meta_json", "images"):
            continue
        a = np.ascontiguousarray(arrays[name])
        if a.dtype.kind == "f":
            a = np.where(np.isnan(a), np.array(np.nan, dtype=a.dtype), a)
        h.update(name.encode("utf-8") + b"\0")
        h.update(a.dtype.str.encode("ascii") + b"\0")
        h.update(",".join(str(n) for n in a.shape).encode("ascii") + b"\0")
        h.update(a.tobytes(order="C"))
    return h.hexdigest()
