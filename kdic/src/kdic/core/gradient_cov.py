"""The WG gradient-covariance block: kept at solve time, composed over chained references, written as a sidecar
(plan S8 track A, hook commit A-H1, rule 3; STAGE_B_SEAMS F1, F5-F7, F13; KR-080, KR-223).

Provenance: written by the S8 track A builder from plans/S8_S9_TRACKS.md section 2 rule 3 and the contract
validation/contracts/kdic_s8_outputs.schema.json (kdic-gradient-covariance/1); no third-party code.

The WG strain is the point's own gradient parameters, so its sigma comes from the solver's own covariance of
(u, du/dx, du/dy, v, dv/dx, dv/dy), the one `PairSolver.solve` computes at every solved point (S6's
`point_covariance` in true units). Nothing here recomputes it: `keeps` reads the keep decision from the effective
settings (strain method WG, GPG row A9), `block` takes the sub-block of the solver's array, `compose` accumulates it
over the increments of a chained reference by the rule S7 uses for var_u (sum of the increments' covariances, first
order in the composition; an upper bound, lead ruling 10), and `write_sidecar` writes `gradient_covariance.npz`
after the result files and before provenance.json and the manifest (the run-folder sidecar rule, F13). The block is
not part of refresults/2 or of `result_digest` (contract rule (4)); the sidecar names the run's `result_digest` and
`read_sidecar` refuses another.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from kdic.io.schema import load_npz, save_npz
from kdic.seeds import local_job_key

SCHEMA = "kdic-gradient-covariance/1"
SIDECAR = "gradient_covariance.npz"
PARAMETER_ORDER = ("u", "dudx", "dudy", "v", "dvdx", "dvdy")
SOLVER_NAMES = ("u", "u_x", "u_y", "v", "v_x", "v_y")       # the same six in `Basis.param_names`
UNITS = "px^2 for (u, v) pairs, px for a displacement with a gradient, 1 for two gradients"
UPPER_BOUND = ("upper bound: the gradient covariance is accumulated in quadrature over the increments (first order "
               "in the composition; KR-051 (a), lead ruling 10)")
CHAINED = ("incremental", "partitioned", "leapfrog")
_UPPER = np.triu_indices(6)


def keeps(settings) -> bool:
    """True when the run keeps the block: its effective strain method is WG (GPG row A9). No caller passes a flag."""
    method = settings.qoi.strain_method
    return method is not None and method.kind == "WG"


def indices(basis) -> list[int]:
    """Indices of (u, u_x, u_y, v, v_x, v_y) in the basis' parameter order."""
    return [basis.param_names.index(name) for name in SOLVER_NAMES]


def block(cov: np.ndarray, basis) -> np.ndarray:
    """(n, 6, 6): the true-unit covariance's sub-block of the six WG parameters (the solver's own array)."""
    i = indices(basis)
    return np.asarray(cov)[:, i][:, :, i]


def kept(value) -> np.ndarray | None:
    """The block, or None when none is kept (None, or a batch's (n, 0, 0) placeholder)."""
    return None if value is None or np.shape(value)[-2:] != (6, 6) else value


def compose(previous: np.ndarray | None, increment: np.ndarray | None) -> np.ndarray | None:
    """The accumulated block after one more increment (None when the increment keeps none)."""
    increment = kept(increment)
    if increment is None:
        return None
    return increment if previous is None else previous + increment


def _run_id(run_dir: Path, result) -> str:
    """provenance.json's run_id rule (`io.provenance.build_provenance`): the job key of the inputs and the requested
    settings id of the folder's settings.json (provenance.json is written after the sidecar)."""
    doc = json.loads((run_dir / "settings.json").read_text(encoding="utf-8"))
    return f"local-{local_job_key(list(result.image_sha256), doc['settings_id'])[:16]}"


def write_sidecar(run_dir, result) -> Path | None:
    """Write `gradient_covariance.npz` into the run folder `run_dir`; None and no file when the result has no block."""
    if getattr(result, "gradient_cov", None) is None:
        return None
    from kdic.release import release_identity  # noqa: PLC0415  (keeps core light; release imports kdic.__init__)
    run_dir = Path(run_dir)
    mode = result.blocks.get("reference", {}).get("mode")
    meta = {"schema": SCHEMA, "release": release_identity(), "run_id": _run_id(run_dir, result),
            "result_digest": result.blocks["result_digest"], "parameter_order": list(PARAMETER_ORDER),
            "entries": [[int(i), int(j)] for i, j in zip(*_UPPER)], "units": UNITS,
            "arrays": {"gradient_cov": {"dtype": "f8", "shape": ["F", "P", 21]}},
            "labels": [UPPER_BOUND] if mode in CHAINED else []}
    arrays = {"gradient_cov": np.ascontiguousarray(result.gradient_cov[..., _UPPER[0], _UPPER[1]], dtype=np.float64),
              "meta_json": np.array(json.dumps(meta, sort_keys=True, ensure_ascii=False, allow_nan=False))}
    return save_npz(run_dir / SIDECAR, arrays)


def read_sidecar(run_dir, result_digest: str) -> np.ndarray:
    """The (F, P, 6, 6) block of a run folder's sidecar. Raises FileNotFoundError when the folder has none, and
    ValueError when the sidecar is not kdic-gradient-covariance/1 or names another result_digest."""
    path = Path(run_dir) / SIDECAR
    if not path.is_file():
        raise FileNotFoundError(f"{path}: no gradient-covariance sidecar (the run's strain method is not WG)")
    arrays = load_npz(path)
    meta = json.loads(str(arrays["meta_json"][()]))
    if meta.get("schema") != SCHEMA:
        raise ValueError(f"{path}: not a {SCHEMA} sidecar (schema {meta.get('schema')!r})")
    if meta.get("result_digest") != result_digest:
        raise ValueError(f"{path}: the sidecar names result_digest {meta.get('result_digest')}, not this result's "
                         f"{result_digest}; fix: read the sidecar of the run folder this result came from")
    flat = np.asarray(arrays["gradient_cov"], dtype=np.float64)
    out = np.empty(flat.shape[:-1] + (6, 6))
    out[..., _UPPER[0], _UPPER[1]] = flat
    out[..., _UPPER[1], _UPPER[0]] = flat
    return out
