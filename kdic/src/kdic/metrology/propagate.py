"""Propagation of the predicted sigma to strain and other linear QOIs (KR-223, KR-080 (c); plan S8 track A, rule 3).

Provenance: I0 stub written by the S8 I0 agent from plans/S8_S9_TRACKS.md section 2 (interface stubs); bodies
written by the S8 track A builder from the plan (A4, rule 3) and KR-080/KR-223 (specification level) and from theory
(the first-order propagation of a covariance through a Jacobian; the Daleckii-Krein derivative of the matrix
logarithm); no third-party code.

WG (rule 3): the strain is the point's own gradient parameters, so its sigma is the solver's own covariance block
(A-H1, `core.gradient_cov`), read in memory or from the run folder's sidecar with its `result_digest` checked. The
gradients and small strain are linear in the block (exact); Green-Lagrange, Almansi and Hencky go through the
measure's Jacobian in the gradient at the measured gradient (first order, labelled). A run without the block keeps its
strain values and gets a refusal of the sigma with rule 3's fix; an FA-GN run gets "not computed" (S6's FA-GN reason,
contract rule (1)); a chained reference carries the upper-bound label (rule (2), lead ruling 10).
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np

from kdic.core import gradient_cov as gcov
from kdic.metrology import linear_forms as lf
from kdic.metrology.linear_forms import LinearForm, PairImages  # noqa: F401 (API)
from kdic.metrology import uncertainty as _uq
from kdic.metrology.uncertainty import PREDICTED_LABEL

# S6's text (landed lane/S6 metrology/uncertainty.py:50); this base predates it, so the same words stand in until the
# rebase onto landed S6 makes the getattr find it (A's log, rebase list).
FAGN_SIGMA_WITHHELD = getattr(_uq, "FAGN_SIGMA_WITHHELD",
                              "not validated for FA-GN: per-point sigma under-predicts at small subsets")
WG_NO_BLOCK = ("rule: WG strain sigma is the solver's own gradient covariance, kept at solve time (plan S8 rule 3); "
               "cause: this run was analysed with another strain method, so it holds no gradient-covariance block; "
               "fix: re-run the analysis with strain method WG in the settings (row A9); next step: k-dic strain on "
               "the new run folder gives the WG strain with its sigma")
WG_METHOD = "gradient covariance block"
NAMES = ("dudx", "dudy", "dvdx", "dvdy", "exx", "eyy", "exy")
_G4 = [1, 2, 4, 5]                                   # (ux, uy, vx, vy) in the block's (u, ux, uy, v, vx, vy) order
FIRST_ORDER = "first order in the gradient (the {measure} measure's Jacobian at the measured gradient)"


@dataclass(frozen=True)
class QOISigma:
    """The sigma of one linear QOI: (F, P) or None, its noise model ("independent" or "correlated"), the method,
    the label, the reason when not computed, and the stationary-against-exact check (KR-223 (d))."""

    sigma: Any
    model: str | None
    method: str | None
    label: str | None
    reason: str | None
    exact_check: Any


def linear_operator_sigma(result, operator, *, model=None, method="stationary", images=None,
                          sample=None) -> QOISigma:
    """The sigma of one linear QOI per row (a gauge, an extensometer, a strain stencil): stationary for every row,
    or exact on `sample` rows of `images.frame`; with images and method "stationary", `exact_check` compares the two
    on the sample (KR-223 (d)). operator: a `LinearForm`; a mask-ROI run's exact form takes `PairImages(mask=...)`."""
    w = np.asarray(operator.weights, np.float64)[:, :, None, :]
    out = _sigmas(result, np.asarray(operator.points), np.asarray(operator.index), w, ("q",), None,
                  model=model, method=method, images=images, sample=sample)
    return out["q"]


def strain_sigma(result, field, settings, **kw) -> dict[str, QOISigma]:
    """dudx, dudy, dvdx, dvdy, exx, eyy, exy of a CD or PLS strain field (rule 3): the stationary form for every
    point, the exact form on a sample when `images` (a `PairImages`) are given; keywords as `linear_operator_sigma`,
    plus `mask` (a mask-ROI run's mask image for the exact form, `run_mask.mask_of_run`).
    A WG field takes the solver's own block (`wg_strain_sigma`), its one canonical path."""
    if getattr(field, "method", None) == "WG":
        return wg_strain_sigma(result, field)
    from kdic.metrology.strain_operator import strain_operator
    op = strain_operator(result, settings)
    w = np.zeros(op.weights.shape[:2] + (4, 2))
    w[..., 0, 0], w[..., 1, 0] = op.weights[..., 0], op.weights[..., 1]          # dudx, dudy on u
    w[..., 2, 1], w[..., 3, 1] = op.weights[..., 0], op.weights[..., 1]          # dvdx, dvdy on v
    return _sigmas(result, op.points, op.offsets[..., 0], w, _GRAD4, field, **kw)


# ------------------------------------------------------------------ CD, PLS and linear QOIs (rule 3)
_GRAD4 = ("dudx", "dudy", "dvdx", "dvdy")
STATIONARY = "stationary approximation: local sigma times the subset kernel autocorrelation K*K (KR-223)"
EXACT = "exact influence-function form (KR-223)"
LOWPASS_WITHHELD = ("not valid for smoothed images: the run applied the preprocess operation gaussian_lowpass, so its "
                    "predicted sigma is withheld (PREP coordination item C7)")
PREP_EXACT_REFUSED = ("rule: the exact form uses the images the run correlated (plan S8 rule 3); cause: this run "
                      "applied the preprocess operations {ops}, and this run folder does not hold the prepared images; "
                      "fix: use --sigma stationary, labelled; next step: the exact form follows once PREP's record "
                      "replays the prepared images and checks their sha256")
AVERAGED_EXACT_REFUSED = ("rule: for an averaged reference the exact form uses images[0] as recorded with the recorded "
                          "reference noise var_ref / N (plan S8 rule 3); cause: this build does not yet read S7b-2's "
                          "averaged-reference record (average_n = {n}); fix: use --sigma stationary, labelled; next "
                          "step: the exact form follows when S7b-2's record is on the base")
NO_IMAGES = ("rule: the exact form needs the images the run correlated (plan S8 rule 3); cause: no images were given; "
             "fix: pass images=PairImages(reference, current, noise), or use method='stationary'")


def _preprocess_ops(s: dict) -> list[str]:
    ops = [op for op in s.get("image_filtering") or [] if isinstance(op, dict) and op.get("kind") == "preprocess"]
    return [str(dict(op.get("params") or {}).get("name", "?")) for op in ops]


ROBUST_EXACT_REFUSED = ("rule: the exact form solves every point again at the settings' one subset size on the "
                        "images as read (plan S8 rule 3); cause: this run used {what} (unit RQ5), which that solve "
                        "does not apply; fix: use --sigma stationary, labelled")


def _robust_matching(s: dict) -> list[str]:
    """Unit RQ5's options in a run's effective settings: adaptive subsets, match prefilters."""
    out = ["adaptive subsets"] if (s.get("subset") or {}).get("adaptive") else []
    names = [str(dict(op.get("params") or {}).get("name", "?")) for op in s.get("image_filtering") or []
             if isinstance(op, dict) and op.get("kind") == "match_prefilter"]
    return out + ([f"the match prefilter {', '.join(names)}"] if names else [])


def _withheld(s: dict) -> str | None:
    if s.get("shape_function", {}).get("solver") == "fagn":
        return FAGN_SIGMA_WITHHELD
    return LOWPASS_WITHHELD if "gaussian_lowpass" in _preprocess_ops(s) else None


def _pixel_rho(result):
    for doc in result.blocks.get("noise_model") or []:
        ac = doc.get("autocorrelation") if isinstance(doc, dict) else None
        if ac and ac.get("correlated"):
            return _uq.rho_table(SimpleNamespace(lags=[tuple(lag) for lag in ac["lags"]], rho=ac["rho"]))
    raise ValueError("the correlated model needs the pixel autocorrelation of the run's noise model, and this run's "
                     "noise_model block holds none (KR-223)")


def _rows(points, frame: int, sample) -> np.ndarray:
    rows = np.flatnonzero(np.asarray(points)[:, 0] == frame)
    if sample is None or rows.size == 0:
        return rows
    if np.isscalar(sample):
        return rows[np.unique(np.linspace(0, rows.size - 1, min(int(sample), rows.size)).astype(int))]
    return np.asarray(sample, dtype=np.int64)


def _variances(cov, names, field, pts) -> dict:
    v = {n: cov[:, k, k] for k, n in enumerate(names)}
    if field is None:
        return v
    s = field.strain
    if s.measure in ("small", "gradient"):
        v.update(exx=cov[:, 0, 0], eyy=cov[:, 3, 3], exy=(cov[:, 1, 1] + cov[:, 2, 2] + 2 * cov[:, 1, 2]) / 4)
        return v
    f, p = pts[:, 0], pts[:, 1]
    v3 = _first_order(cov, measure_jacobians(s.dudx[f, p], s.dudy[f, p], s.dvdx[f, p], s.dvdy[f, p], s.measure))
    v.update(exx=v3[:, 0], eyy=v3[:, 1], exy=v3[:, 2])
    return v


def _exact(result, s, images, index, weights, pixel_rho, mask=None):
    if images is None:
        raise ValueError(NO_IMAGES)
    ops = [o for o in _preprocess_ops(s) if o != "identity"]
    if ops:
        raise ValueError(PREP_EXACT_REFUSED.format(ops=", ".join(ops)))
    n_avg = int((s.get("reference") or {}).get("average_n") or 1)
    if n_avg > 1:
        raise ValueError(AVERAGED_EXACT_REFUSED.format(n=n_avg))
    robust = _robust_matching(s)                                   # unit RQ5
    if robust:
        raise ValueError(ROBUST_EXACT_REFUSED.format(what=" and ".join(robust)))
    from kdic.settings import AnalysisSettings
    settings = AnalysisSettings.from_document(result.blocks["settings"])
    pair = lf.pair_of(result, images)
    pair = pair if mask is None else dataclasses.replace(pair, mask=mask)
    return lf.exact_for_rows(result, pair, settings, index, weights, pixel_rho)



def _stationary(result, s, points, index, weights, pixel_rho):
    if result.sigma_u is None or result.sigma_v is None:
        raise ValueError("the stationary form needs the run's predicted sigma_u and sigma_v (KR-080), and this run "
                         "has none")
    from kdic.core.basis import get_basis
    sub = s["subset"]
    rho = lf.subset_correlation(sub["size"], get_basis(s["shape_function"]["family"]).degree,
                                sub.get("shape", "square"), pixel_rho)
    cov_uv = np.zeros(np.shape(result.sigma_u)) if result.cov_uv is None else result.cov_uv
    return lf.stationary_cov(result.x, result.y, points, index, weights, result.sigma_u, result.sigma_v, cov_uv, rho)


def _label(result, text, model, field) -> str:
    parts = [f"{text} ({PREDICTED_LABEL})", f"noise model: {model}"]
    if field is not None and field.strain.measure not in ("small", "gradient"):
        parts.append(FIRST_ORDER.format(measure=field.strain.measure))
    if result.blocks.get("reference", {}).get("mode") in gcov.CHAINED:
        parts.append(gcov.UPPER_BOUND)
    return "; ".join(parts)


def _sigmas(result, points, index, weights, names, field, *, model=None, method="stationary", images=None,
            sample=None, mask=None) -> dict[str, QOISigma]:
    if method not in ("stationary", "exact"):
        raise ValueError(f"method must be 'stationary' or 'exact', got {method!r}")
    s = _effective(result)
    model = noise_model_name(result) if model is None else model
    if model not in ("independent", "correlated"):
        raise ValueError(f"model must be 'independent' or 'correlated', got {model!r}")
    text = STATIONARY if method == "stationary" else EXACT
    names_all = names + (("exx", "eyy", "exy") if field is not None else ())
    reason = _withheld(s)
    if reason is not None:
        return {n: QOISigma(None, model, text, None, reason, None) for n in names_all}
    pixel_rho = _pixel_rho(result) if model == "correlated" else None
    points, index = np.asarray(points, np.int64), np.asarray(index, np.int64)
    exact = None
    if images is not None or method == "exact":
        rows = _rows(points, int(getattr(images, "frame", 0)), sample)
        cov_e = _exact(result, s, images, index[rows], weights[rows], pixel_rho, mask)
        exact = (rows, _variances(cov_e, names, field, points[rows]))
    if method == "stationary":
        cov = _stationary(result, s, points, index, weights, pixel_rho)
        at, var = np.arange(points.shape[0]), _variances(cov, names, field, points)
    else:
        at, var = exact
    check = None if exact is None or method == "exact" else _check(points, exact, var)
    label = _label(result, text, model, field)
    out = {}
    for n in names_all:
        sigma = np.full((result.n_frames, result.n_points), np.nan)
        with np.errstate(invalid="ignore"):
            sigma[points[at, 0], points[at, 1]] = np.sqrt(var[n])
        sigma.setflags(write=False)
        out[n] = QOISigma(sigma, model, text, label, None, check)
    return out


def _check(points, exact, var) -> dict:
    """KR-223 (d): the stationary sigma against the exact one on the sample rows, the largest |ratio - 1| per QOI."""
    rows, ex = exact
    with np.errstate(invalid="ignore", divide="ignore"):
        st = {n: np.sqrt(var[n][rows]) for n in ex}
        exs = {n: np.sqrt(ex[n]) for n in ex}
        rel = {n: np.abs(st[n] / exs[n] - 1) for n in ex}
    worst = {n: float(np.nanmax(r)) if np.isfinite(r).any() else None for n, r in rel.items()}
    return {"rows": points[rows].tolist(), "exact": {n: exs[n].tolist() for n in ex},
            "stationary": {n: st[n].tolist() for n in ex}, "max_rel_diff": worst,
            "worst": max((w for w in worst.values() if w is not None), default=None)}


def strain_noise(result, field, settings, images, *, component="dvdy", sample=None) -> dict:
    """KR-073 (c)'s n_eps = sqrt(mean sigma^2) of `component` over the sample points, by the exact influence form at
    q = 0 on the reference alone (images.current None), with the stationary value and their ratio beside it (lead
    ruling 45 (b))."""
    if images.current is not None:
        raise ValueError("n_eps is propagated at q = 0 on the reference alone (ruling 45 (b)): give images.current "
                         "None")
    q = strain_sigma(result, field, settings, method="stationary", images=images, sample=sample)[component]
    if q.reason is not None:
        return {"exact": None, "stationary": None, "ratio": None, "points": 0, "reason": q.reason}
    ex = np.asarray(q.exact_check["exact"][component])
    st = np.asarray(q.exact_check["stationary"][component])
    ok = np.isfinite(ex) & np.isfinite(st)
    n_ex, n_st = float(np.sqrt(np.mean(ex[ok] ** 2))), float(np.sqrt(np.mean(st[ok] ** 2)))
    return {"exact": n_ex, "stationary": n_st, "ratio": n_st / n_ex, "points": int(ok.sum()), "reason": None,
            "label": f"n_eps ({component}) by the {EXACT} at q = 0 on the reference alone; {q.label}"}


# ------------------------------------------------------------------ WG
def _effective(result) -> dict:
    return dict(result.blocks.get("settings", {}).get("settings", {}))


def noise_model_name(result) -> str:
    """KR-223's model of the run: "correlated" when any pair used the correlated noise model, else "independent"."""
    docs = result.blocks.get("noise_model") or []
    return "correlated" if any(isinstance(d, dict) and d.get("model") == "correlated" for d in docs) else "independent"


def _labels(result, measure: str, linear: bool) -> str:
    parts = [f"WG strain sigma from the solver's gradient covariance ({PREDICTED_LABEL})"]
    if not linear:
        parts.append(FIRST_ORDER.format(measure=measure))
    if result.blocks.get("reference", {}).get("mode") in gcov.CHAINED:
        parts.append(gcov.UPPER_BOUND)
    return "; ".join(parts)


def _not_computed(model, reason) -> dict[str, QOISigma]:
    return {n: QOISigma(None, model, WG_METHOD, None, reason, None) for n in NAMES}


def measure_jacobians(ux, uy, vx, vy, measure: str) -> np.ndarray:
    """(..., 3, 4): d(exx, eyy, exy) / d(ux, uy, vx, vy) of a first-order measure (green_lagrange, almansi, hencky)
    at the gradient; the public name G's gauge sigma reads (lead ruling 58 1.28 (d))."""
    shape = np.shape(ux)
    f = np.zeros(shape + (2, 2))
    f[..., 0, 0], f[..., 0, 1], f[..., 1, 0], f[..., 1, 1] = 1 + ux, uy, vx, 1 + vy
    units = [(0, 0), (0, 1), (1, 0), (1, 1)]                       # dF of ux, uy, vx, vy
    jac = np.full(shape + (3, 4), np.nan)
    ok = np.isfinite(f).all(axis=(-2, -1))
    if measure == "green_lagrange":                                 # E = (F^T F - I) / 2
        for k, (i, j) in enumerate(units):
            df = np.zeros((2, 2))
            df[i, j] = 1.0
            d = (np.swapaxes(f, -1, -2) @ df + df.T @ f) / 2
            jac[..., :, k] = np.stack([d[..., 0, 0], d[..., 1, 1], d[..., 0, 1]], -1)
        return jac
    if measure == "almansi":                                        # e = (I - B^-1) / 2, B = F F^T
        b = f @ np.swapaxes(f, -1, -2)
        det = b[..., 0, 0] * b[..., 1, 1] - b[..., 0, 1] * b[..., 1, 0]
        inv = np.stack([np.stack([b[..., 1, 1], -b[..., 0, 1]], -1), np.stack([-b[..., 1, 0], b[..., 0, 0]], -1)],
                       -2) / det[..., None, None]
        for k, (i, j) in enumerate(units):
            df = np.zeros((2, 2))
            df[i, j] = 1.0
            db = df @ np.swapaxes(f, -1, -2) + f @ df.T
            d = inv @ db @ inv / 2
            jac[..., :, k] = np.stack([d[..., 0, 0], d[..., 1, 1], d[..., 0, 1]], -1)
        return jac
    # hencky: h = ln(C) / 2, C = F^T F; Daleckii-Krein: d ln C = V (G o (V^T dC V)) V^T
    c = np.swapaxes(f, -1, -2) @ f
    lam, vec = np.full(shape + (2,), np.nan), np.full(shape + (2, 2), np.nan)
    lam[ok], vec[ok] = np.linalg.eigh(c[ok])
    l1, l2 = lam[..., 0], lam[..., 1]
    d = l1 - l2
    with np.errstate(divide="ignore", invalid="ignore"):
        off = np.where(d == 0, 1 / l2, np.log1p(d / l2) / np.where(d == 0, 1.0, d))
    g = np.stack([np.stack([1 / l1, off], -1), np.stack([off, 1 / l2], -1)], -2)
    vt = np.swapaxes(vec, -1, -2)
    for k, (i, j) in enumerate(units):
        df = np.zeros((2, 2))
        df[i, j] = 1.0
        dc = np.swapaxes(f, -1, -2) @ df + df.T @ f
        dl = vec @ (g * (vt @ dc @ vec)) @ vt / 2
        jac[..., :, k] = np.stack([dl[..., 0, 0], dl[..., 1, 1], dl[..., 0, 1]], -1)
    return jac


_jacobians = measure_jacobians      # the old private name, read by lane/S8g's gauge_sigma until G switches (notes file)


def _first_order(c4: np.ndarray, jac: np.ndarray) -> np.ndarray:
    """(..., 3) variances j . C . j, summed term by term in a fixed order."""
    out = np.zeros(jac.shape[:-1])
    for a in range(4):
        for b in range(4):
            out = out + jac[..., a] * c4[..., None, a, b] * jac[..., b]
    return out


def wg_strain_sigma(result, field, *, gradient_cov=None) -> dict[str, QOISigma]:
    """WG from the solver's kept gradient-covariance block (rule 3).

    result: the run's `DisplacementResult`; field: its WG `metrology.strain.StrainField`; gradient_cov: (F, P, 6, 6)
    (u, ux, uy, v, vx, vy), else `result.gradient_cov` (in memory) or the block `load_gradient_covariance` read.
    Returns a QOISigma per quantity of NAMES: sigma (F, P), NaN where the strain has no value."""
    if getattr(field, "method", None) != "WG":
        raise ValueError(f"wg_strain_sigma needs a WG strain field, got {getattr(field, 'method', None)!r}; CD, PLS "
                         "and FE_triangle take strain_sigma (the stationary or exact form)")
    model = noise_model_name(result)
    if _effective(result).get("shape_function", {}).get("solver") == "fagn":
        return _not_computed(model, FAGN_SIGMA_WITHHELD)
    block = gcov.kept(result.gradient_cov) if gradient_cov is None else np.asarray(gradient_cov, dtype=np.float64)
    if block is None:
        return _not_computed(model, WG_NO_BLOCK)
    shape = (result.n_frames, result.n_points)
    if block.shape != shape + (6, 6):
        raise ValueError(f"gradient_cov must have shape (F, P, 6, 6) = {shape + (6, 6)}, got {block.shape}")
    s = field.strain
    good = np.asarray(field.status) == 0
    var = {"dudx": block[..., 1, 1], "dudy": block[..., 2, 2], "dvdx": block[..., 4, 4], "dvdy": block[..., 5, 5]}
    linear = s.measure in ("small", "gradient")
    if linear:
        var.update(exx=block[..., 1, 1], eyy=block[..., 5, 5],
                   exy=(block[..., 2, 2] + block[..., 4, 4] + 2 * block[..., 2, 4]) / 4)
    else:
        c4 = block[..., _G4, :][..., :, _G4]
        v3 = _first_order(c4, measure_jacobians(s.dudx, s.dudy, s.dvdx, s.dvdy, s.measure))
        var.update(exx=v3[..., 0], eyy=v3[..., 1], exy=v3[..., 2])
    label = _labels(result, s.measure, linear)
    out = {}
    for name in NAMES:
        with np.errstate(invalid="ignore"):
            sigma = np.where(good, np.sqrt(var[name]), np.nan)
        sigma.setflags(write=False)
        out[name] = QOISigma(sigma, model, WG_METHOD, label, None, None)
    return out


def load_gradient_covariance(run_dir, result):
    """The run folder's kdic-gradient-covariance/1 sidecar as (F, P, 6, 6); refuses another result_digest."""
    return gcov.read_sidecar(run_dir, result.blocks["result_digest"])
