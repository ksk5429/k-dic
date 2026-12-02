"""Lens correction after correlation of a results file's arrays, and the `kdic-lens-corrected/1` file beside it
(spec 003 Story 5 scenarios 6-7; FR-016, FR-034, FR-035; D-73a; contract §4.3, §7; plan C9, lead ruling 3:
form (b), a separate file, RSV2 unchanged).

Provenance: written by lane PREP builder B from contract §4.3 (the chain rule and the transport of a covariance
through a Jacobian; specification level); no third-party code.

`correct_result(arrays, model)` takes the arrays of a `kdic-refresults/2` file (x, y in full-frame recorded
pixels, the crop offset already undone; u, v total from images[0]) and returns new arrays; none it is given
changes:
- positions and displacements: X' = U(X), x' = U(X + u), u' = x' - X' (per frame and point; NaN stays NaN);
- gradients, for the shape-function group `sf_*` and the strain group `d*` when given (all four or none):
  F' = J_U(x) F J_U(X)^-1 = J_D(x')^-1 F J_D(X') with F = I + grad u (FR-034), so strain measures computed from
  F' are those of the ideal frame;
- covariance, when the sigma triple is given: C' = J_U(x) C J_U(x)^T (the reference position is exact).
The results file keeps the measured arrays (FR-035); the corrected ones go into `result_lens_corrected.npz`,
schema `kdic-lens-corrected/1`, written once, before the run folder is sealed (never overwritten).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping

import numpy as np

from kdic.image.distortion import LensModel, jacobian, undistort

LENS_CORRECTED_SCHEMA = "kdic-lens-corrected/1"
LENS_CORRECTED_FILE = "result_lens_corrected.npz"
GRADIENTS = ("dudx", "dudy", "dvdx", "dvdy")
GROUPS = {"sf_": tuple(f"sf_{k}" for k in GRADIENTS), "": GRADIENTS}
SIGMA = ("sigma_u", "sigma_v", "cov_uv")
ARRAYS = (("x_lens", "y_lens", "u_lens", "v_lens") + tuple(f"sf_{k}_lens" for k in GRADIENTS)
          + tuple(f"{k}_lens" for k in GRADIENTS) + tuple(f"{k}_lens" for k in SIGMA))


def _group(arrays: Mapping, names: tuple[str, ...], what: str) -> tuple[np.ndarray, ...] | None:
    present = [n for n in names if n in arrays]
    if not present:
        return None
    if len(present) != len(names):
        raise ValueError(f"the {what} group is all or none (RSV2 §2): given {present}")
    return tuple(np.asarray(arrays[n], dtype=np.float64) for n in names)


def _inverse(J: np.ndarray) -> np.ndarray:
    a, b, c, d = J[..., 0, 0], J[..., 0, 1], J[..., 1, 0], J[..., 1, 1]
    det = a * d - b * c
    out = np.empty_like(J)
    out[..., 0, 0], out[..., 0, 1], out[..., 1, 0], out[..., 1, 1] = d / det, -b / det, -c / det, a / det
    return out


def _matrix(parts) -> np.ndarray:
    a, b, c, d = parts
    out = np.empty(a.shape + (2, 2))
    out[..., 0, 0], out[..., 0, 1], out[..., 1, 0], out[..., 1, 1] = a, b, c, d
    return out


def correct_result(arrays: Mapping, model: LensModel) -> dict[str, np.ndarray]:
    """The lens-corrected arrays of contract §4.3 (keys `x_lens` ... `cov_uv_lens`); inputs unchanged."""
    x, y = np.asarray(arrays["x"], dtype=np.float64), np.asarray(arrays["y"], dtype=np.float64)
    u, v = np.asarray(arrays["u"], dtype=np.float64), np.asarray(arrays["v"], dtype=np.float64)
    if x.ndim != 1 or x.shape != y.shape or u.ndim != 2 or u.shape != v.shape or u.shape[1] != x.size:
        raise ValueError(f"x, y must be (P,) and u, v (F, P): got {x.shape}, {y.shape}, {u.shape}, {v.shape}")
    X0, Y0 = undistort(model, x, y)
    x1, y1 = undistort(model, x[None, :] + u, y[None, :] + v)
    out = {"x_lens": X0, "y_lens": Y0, "u_lens": x1 - X0[None, :], "v_lens": y1 - Y0[None, :]}
    JX = np.broadcast_to(jacobian(model, X0, Y0), u.shape + (2, 2))     # J_D at the ideal reference point
    Jx_inv = _inverse(jacobian(model, x1, y1))                          # J_U at the deformed point
    for prefix, names in GROUPS.items():
        parts = _group(arrays, names, f"{prefix} gradient" if prefix else "strain gradient")
        if parts is None:
            continue
        F = _matrix(parts)
        F[..., 0, 0] += 1.0
        F[..., 1, 1] += 1.0
        Fc = Jx_inv @ F @ JX
        for (i, j), name in zip(((0, 0), (0, 1), (1, 0), (1, 1)), names):
            out[f"{name}_lens"] = Fc[..., i, j] - (1.0 if i == j else 0.0)
    sig = _group(arrays, SIGMA, "sigma")
    if sig is not None:
        su, sv, cuv = sig
        C = _matrix((su * su, cuv, cuv, sv * sv))
        Cc = Jx_inv @ C @ np.swapaxes(Jx_inv, -1, -2)
        out["sigma_u_lens"] = np.sqrt(Cc[..., 0, 0])
        out["sigma_v_lens"] = np.sqrt(Cc[..., 1, 1])
        out["cov_uv_lens"] = 0.5 * (Cc[..., 0, 1] + Cc[..., 1, 0])
    return out


def _meta(model: LensModel, names, results_digest: str | None) -> dict:
    return {"schema": LENS_CORRECTED_SCHEMA,
            "frame": f"lens-corrected full-frame pixels (Brown-Conrady inverse of calibration {model.sha256})",
            "measured_frame": "recorded full-frame pixels: x, y, u, v and the gradients of the results file",
            "applied": "after correlation (D-73a); the images were not resampled",
            "lens": model.to_record(), "results_digest": results_digest, "arrays": sorted(names)}


def write_lens_corrected(path, corrected: Mapping, model: LensModel, *, results_digest: str | None = None) -> dict:
    """Write the corrected arrays as `kdic-lens-corrected/1` (npz, no pickles) to a new file; returns the meta.
    An existing file is never overwritten (FR-030)."""
    unknown = sorted(set(corrected) - set(ARRAYS))
    if unknown:
        raise ValueError(f"unknown lens-corrected array names {unknown}; known: {', '.join(ARRAYS)}")
    meta = _meta(model, corrected, results_digest)
    payload = {k: np.asarray(v) for k, v in corrected.items()}
    payload["meta_json"] = np.array(json.dumps(meta, sort_keys=True))
    with open(Path(path), "xb") as fh:                       # "x": refuses an existing file
        np.savez(fh, **payload)
    return meta


def read_lens_corrected(path) -> tuple[dict[str, np.ndarray], dict]:
    """The arrays and the meta of a `kdic-lens-corrected/1` file; another schema or array name is refused."""
    with np.load(Path(path), allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    meta = json.loads(str(data.pop("meta_json", np.array("{}"))))
    if meta.get("schema") != LENS_CORRECTED_SCHEMA:
        raise ValueError(f"{Path(path).name} is not a {LENS_CORRECTED_SCHEMA} file (schema {meta.get('schema')!r})")
    unknown = sorted(set(data) - set(ARRAYS))
    if unknown or sorted(data) != meta.get("arrays"):
        raise ValueError(f"{Path(path).name}: unknown or unlisted arrays {unknown or sorted(data)}")
    return data, meta
