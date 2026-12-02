"""Per-point subset size from the pattern itself, and low-texture points kept with a flag (unit RQ5; D-166, D-166e;
GPG row A6 `Subset.adaptive`).

Provenance: written by the RQ5 builder from the author's direction D-166 to D-166e (53 DECISIONS.md: results on
imperfect images, a doubtful point kept with a flag and a stated uncertainty), KR-012 (texture screening, SSSIG after
Pan et al. 2008 as core/screen.py states it) and K-DIC's own solver (core/pairsolve.py); no third-party code.

Off unless `AnalysisSettings.subset.adaptive` holds an `AdaptiveSubset`; then `wrap` turns a pair's `PairSolver` into
an `AdaptivePairSolver`, a `PairSolver` whose `solve` works on a ladder of subset sizes S0 < S1 < ... (S0 the
settings' size; `AdaptiveSubset.sizes`):

1. Start size, from the reference side only. A point starts at the smallest size whose subset lies inside the image
   and the ROI (KR-027) with no bad reference pixel, and whose predicted translation uncertainty is at most
   `sigma_target_px`: sigma^2 = 2 v h / (h - c)^2 with h = min(sum f_x^2, sum f_y^2), c = G sum var_ref (G =
   `screen.derivative_noise_gain`: the noise's own gradient energy, which the FLAT rule also takes off) and v the mean
   reference noise variance of the subset from the pair's noise model: the translation part of
   metrology/uncertainty.py's sandwich A^-1 B A^-T with E[A] = H - C and B = 2 v H. Without a noise model v is
   (full scale x FALLBACK_NOISE_FRACTION)^2 and c is 0. No size passes: the largest supported size. This number only
   chooses a size; the reported sigma is the solver's own covariance at the size used.
2. Larger subset before a verdict. A point that ends FLAT, DEGENERATE, REJECTED_NOISE, MAX_ITER, DIVERGED or SINGULAR
   is solved again at the next supported size from the same initial warp; the first accepted size is reported. With
   none accepted the reported attempt is the converged, rejected one of highest ZNCC (so its values stay in the
   diagnostics layer), else the verdict of the largest size tried.
Each size has its own `PairSolver` on the same image pair, noise tables and options, with its own acceptance rule
(k_acc at its pixel count) and gate map. Guide nodes and seeds (`guide=True`) take the same ladder. Every step is per
point, so a batch's split never changes a value (KR-044, KR-060). The reported q is in the base scale (S0's
half-width), as every caller expects; `params` are true derivatives whatever the size.

What a run records (`finish`, `with_block`, `write_sidecar`): flag ADAPTED_SUBSET on every dense point whose reported
size exceeds S0, the size itself per frame and point (blocks["adaptive_subset"]["subset_size"], uint16, 0 = not
solved in that pair; adaptive_subset.npz in a run folder), and one run-level sentence in labels.warnings.

Kept low-quality points (`AdaptiveSubset.keep_low_quality`; D-166: "a doubtful point is kept with a flag"). After the
dense solve and its retry ladder, a point that converged but failed the acceptance at every size (status
REJECTED_NOISE) with ZNCC >= `keep_zncc_min` becomes CONVERGED with flag KEPT_LOW_QUALITY, and its sigma_u, sigma_v
are multiplied by sqrt(max(1, znssd_ratio)) (cov_uv and the WG block by the square): the residual it left is
znssd_ratio times what the noise model explains, and a least-squares covariance scales with the residual variance (the
a posteriori variance factor). Guide nodes and seeds are never kept this way: a doubtful node does not spread.

Limits, stated: the discontinuity tests and the residual norm of `frame_hooks.after_dense` judge an adapted point on
the S0 footprint with its reported warp; the acceptance block of the result names the S0 rule and this module's block
the rule of every size; `metrology.neighbour_rho` predicts for S0.
"""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from kdic.core import accept as acc
from kdic.core import screen
from kdic.core.fieldtypes import DenseSolution, SolvedBatch
from kdic.core.pairsolve import PairSolver
from kdic.core.subset import SubsetGeometry, supported_mask
from kdic.io.schema import save_npz
from kdic.status import Flag, Status

if TYPE_CHECKING:
    from kdic.settings import AnalysisSettings
    from kdic.settings_match import AdaptiveSubset

SCHEMA = "kdic-adaptive-subset/1"
SIDECAR = "adaptive_subset.npz"
FALLBACK_NOISE_FRACTION = 1.0 / 256.0     # sigma_I / full scale assumed for the start size without a noise model [prop]
BLOCK = 2048                              # points per block of the SSSIG gather (memory bound)
ESCALATE = tuple(int(s) for s in (Status.FLAT, Status.DEGENERATE, Status.REJECTED_NOISE, Status.MAX_ITER,
                                  Status.DIVERGED, Status.SINGULAR))
_OK, _REJECTED, _UNREACHED = int(Status.CONVERGED), int(Status.REJECTED_NOISE), int(Status.NOT_REACHED)
_FIELDS = ("q", "params", "exit_reason", "status", "zncc", "znssd_ratio", "iterations", "sigma_u", "sigma_v",
           "cov_uv", "r_t", "gradient_cov")
SIGMA_SCALING = ("sigma_u and sigma_v of a KEPT_LOW_QUALITY point are the predicted values times "
                 "sqrt(max(1, znssd_ratio)) (cov_uv and the gradient covariance times the square): the a posteriori "
                 "variance factor of its residual")


def _order(basis) -> np.ndarray:
    return np.concatenate([basis.mono_ex + basis.mono_ey] * 2).astype(float)


@dataclass(frozen=True, eq=False)
class AdaptivePairSolver(PairSolver):
    """A `PairSolver` that solves each point at the subset size its pattern needs (module docstring). The base fields
    are the pair's solver at the settings' size S0; `_rungs` its copies at the larger sizes; `_size_map` (H, W) uint16
    and `_accepted_map` (H, W) bool hold, per integer centre, the size and acceptance of the run-basis attempt that
    `core.dense` reports (the first accepted one, else the first), read back by `sizes_of`."""

    _adaptive: AdaptiveSubset | None = field(default=None, repr=False)
    _rungs: tuple = field(default=(), repr=False)
    _size_map: np.ndarray | None = field(default=None, repr=False)
    _accepted_map: np.ndarray | None = field(default=None, repr=False)
    _support: dict = field(default_factory=dict, repr=False)     # ladder index -> (H, W) bool, made on first use

    @property
    def sizes(self) -> tuple[int, ...]:
        """The ladder's subset sizes in px, S0 first."""
        return (int(self.geometry.size),) + tuple(int(r.geometry.size) for r in self._rungs)

    @property
    def rules(self) -> dict[str, dict]:
        """The applied acceptance rule of every size, {size in px (text): rule document}."""
        return {str(int(s.geometry.size)): s.rule.to_dict() for s in (self,) + self._rungs}

    # ------------------------------------------------------------------ the start size (reference side only)
    def _predicted_variance(self, geometry: SubsetGeometry, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        """(n,) the translation variance (px^2) the subset's SSSIG predicts (module docstring, item 1)."""
        t = self.pair.tables
        noisy = self._model is not None
        gain = screen.derivative_noise_gain(self.pair.degree)
        fallback = (float(self.pair.full_scale) * FALLBACK_NOISE_FRACTION) ** 2
        out = np.empty(xs.size)
        xi, yi = xs.astype(np.int64), ys.astype(np.int64)
        for start in range(0, xs.size, BLOCK):
            sl = slice(start, start + BLOCK)
            rows = yi[sl, None] + geometry.dy[None, :]
            cols = xi[sl, None] + geometry.dx[None, :]
            sxx = np.square(t.fx[rows, cols]).sum(axis=1)
            syy = np.square(t.fy[rows, cols]).sum(axis=1)
            svar = self._ref_var[rows, cols].sum(axis=1) if noisy else np.zeros(rows.shape[0])
            raw = np.minimum(sxx, syy)
            net = raw - gain * svar
            v = svar / geometry.n_pix if noisy else np.full(rows.shape[0], fallback)
            with np.errstate(divide="ignore", invalid="ignore"):
                out[sl] = np.where(net > 0.0, 2.0 * v * raw / np.square(net), np.inf)
        return out

    def _supported(self, i: int) -> np.ndarray:
        """(H, W) bool: the centres whose subset of ladder index i, and of every smaller index, lies inside the image
        and the ROI and holds no bad reference pixel (`subset.supported_mask`; made once per pair and size, so a
        solve call reads it instead of summing the ROI again)."""
        got = self._support.get(i)
        if got is None:
            g = self.geometry if i == 0 else self._rungs[i - 1].geometry
            got = supported_mask(g, self.shape, self.roi_mask)
            if self.pair.ref_bad.any():
                got = got & supported_mask(g, self.shape, self.pair.ref_bad == 0)
            self._support[i] = got = got if i == 0 else got & self._supported(i - 1)
        return got

    def levels(self, xs, ys) -> tuple[np.ndarray, np.ndarray]:
        """(first, top): per point the ladder index it starts at and the largest index whose subset is supported
        (inside the image and the ROI, no bad reference pixel). A point whose S0 subset is not supported has 0, 0 (the
        base solver then labels it OUT_OF_BOUNDS or NAN_INPUT, as without this module)."""
        xs, ys = self._points(xs, ys)
        geometries = [self.geometry] + [r.geometry for r in self._rungs]
        h, w = self.shape
        xi, yi = xs.astype(np.int64), ys.astype(np.int64)
        inside = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
        supported = []
        top = np.zeros(xs.size, dtype=np.int64)
        for i in range(len(geometries)):
            ok = np.zeros(xs.size, dtype=bool)
            ok[inside] = self._supported(i)[yi[inside], xi[inside]]
            top[ok] = i
            supported.append(ok)
        first = top.copy()
        undecided = supported[0].copy()
        target = float(self._adaptive.sigma_target_px) ** 2
        for i, g in enumerate(geometries):
            sel = np.flatnonzero(undecided & supported[i])
            if sel.size == 0:
                break
            good = self._predicted_variance(g, xs[sel], ys[sel]) <= target
            first[sel[good]] = i
            undecided[sel[good]] = False
        return first, top

    # ------------------------------------------------------------------ solve
    def solve(self, xs, ys, q0, *, guide: bool = False, uncertainty: bool = False) -> SolvedBatch:
        """`PairSolver.solve` on the ladder (module docstring): same arguments, same batch layout, q in the base
        scale. With every point at S0 and none sent to a larger size, the batch is the base solver's own."""
        basis = self.guide_basis if guide else self.basis
        xs, ys = self._points(xs, ys)
        n = xs.size
        q0 = np.asarray(q0, dtype=np.float64)
        if n == 0 or q0.shape != (n, basis.n_params):
            return super().solve(xs, ys, q0, guide=guide, uncertainty=uncertainty)      # its result or refusal
        order, s0 = _order(basis), self.geometry.scale
        params0 = q0 / s0 ** order
        level, top = self.levels(xs, ys)
        used = level.copy()
        out: dict[str, np.ndarray] = {}
        best = np.full(n, -np.inf)                 # ZNCC of the reported converged, rejected attempt
        todo = np.arange(n)
        first_round = True
        while todo.size:
            later = []
            for li in np.unique(level[todo]).tolist():
                sel = todo[level[todo] == li]
                if li == 0:
                    b = super().solve(xs[sel], ys[sel], q0[sel], guide=guide, uncertainty=uncertainty)
                else:
                    rung = self._rungs[li - 1]
                    b = rung.solve(xs[sel], ys[sel], params0[sel] * rung.geometry.scale ** order, guide=guide,
                                   uncertainty=uncertainty)
                accepted = np.asarray(b.accepted)
                more = ~accepted & np.isin(b.status, ESCALATE) & (level[sel] < top[sel])
                if first_round and sel.size == n and li == 0 and not more.any():
                    self._record(xs, ys, used, accepted, guide)
                    return b                                                # the base solver's own batch
                if not out:
                    out = self._blank(n, b)
                rejected = (b.exit_reason == _OK) & (b.status == _REJECTED) & np.isfinite(b.zncc)
                unset = out["exit_reason"][sel] == _UNREACHED
                better = rejected & (b.zncc > best[sel])
                verdict = ~rejected & np.isin(b.status, ESCALATE) & ~np.isfinite(best[sel])
                write = accepted | unset | better | verdict
                idx = sel[write]
                for name in _FIELDS:
                    value = getattr(b, name)[write]
                    if name == "q" and li != 0:
                        value = b.params[write] * s0 ** order
                    out[name][idx] = value
                used[idx] = li
                best[sel[better]] = b.zncc[better]
                later.append(sel[more])
            first_round = False
            todo = np.concatenate(later) if later else np.zeros(0, dtype=np.int64)
            level[todo] += 1
        self._record(xs, ys, used, out["status"] == _OK, guide)
        return SolvedBatch(xs, ys, out["q"], out["params"], out["exit_reason"], out["status"], out["zncc"],
                           out["znssd_ratio"], out["iterations"], out["sigma_u"], out["sigma_v"], out["cov_uv"],
                           r_t=out["r_t"], gradient_cov=out["gradient_cov"])

    @staticmethod
    def _blank(n: int, like: SolvedBatch) -> dict[str, np.ndarray]:
        out = {}
        for name in _FIELDS:
            a = getattr(like, name)
            fill = _UNREACHED if name in ("exit_reason", "status") else (0 if a.dtype.kind in "iu" else np.nan)
            out[name] = np.full((n,) + a.shape[1:], fill, dtype=a.dtype)
        return out

    def _record(self, xs, ys, used, accepted, guide: bool) -> None:
        """Keep the size of the attempt `core.dense` reports for each centre: the first run-basis attempt, replaced
        by the first accepted one (dense's rule: the first accepted rung, else the nearest node's attempt)."""
        if guide:
            return
        yi, xi = ys.astype(np.int64), xs.astype(np.int64)
        accepted = np.asarray(accepted, dtype=bool)
        write = (self._size_map[yi, xi] == 0) | (accepted & ~self._accepted_map[yi, xi])
        self._size_map[yi[write], xi[write]] = np.asarray(self.sizes, dtype=np.uint16)[used[write]]
        self._accepted_map[yi[write], xi[write]] = accepted[write]

    def sizes_of(self, batch: SolvedBatch) -> np.ndarray:
        """(n,) uint16: the subset size in px of each point's reported run-basis attempt; 0 where this solver solved
        no subset at that centre (a point without an accepted guide node)."""
        yi, xi = batch.ys.astype(np.int64), batch.xs.astype(np.int64)
        return np.where(batch.exit_reason != _UNREACHED, self._size_map[yi, xi], 0).astype(np.uint16)

    def gated_count(self, batch: SolvedBatch) -> int:
        """`PairSolver.gated_count` with each point read from the gate map of the size it was reported at."""
        if self._gated is None:
            return 0
        conv = np.asarray(batch.exit_reason) == _OK
        yi, xi = batch.ys[conv].astype(np.int64), batch.xs[conv].astype(np.int64)
        gated = np.array(self._gated[yi, xi], dtype=bool)
        size = self._size_map[yi, xi]
        for rung in self._rungs:
            at = size == rung.geometry.size
            gated[at] = rung._gated[yi[at], xi[at]]
        return int(np.count_nonzero(gated))


def wrap(solver, settings: AnalysisSettings):
    """`solver` itself unless the settings ask for adaptive subsets and it is a plain `PairSolver`; then the
    `AdaptivePairSolver` on the same pair (one more `PairSolver` per larger size: geometry, acceptance rule at its
    pixel count, an own gate map; the image pair and the noise tables are shared, nothing is copied)."""
    rule = settings.subset.adaptive
    if rule is None or type(solver) is not PairSolver:
        return solver
    own = {f.name: getattr(solver, f.name) for f in dataclasses.fields(PairSolver)}
    rungs = []
    for size in rule.sizes(settings.subset.size)[1:]:
        geometry = SubsetGeometry(size, settings.subset.shape, settings.subset.weighting)
        applied = acc.resolve_rule(settings.acceptance, provisional=acc.uses_provisional_k_acc(settings),
                                   noise_available=solver._model is not None, n_pixels=int(geometry.dx.size))
        rungs.append(PairSolver(**{**own, "geometry": geometry, "rule": applied,
                                   "_gated": np.zeros(solver.shape, dtype=bool)}))
    return AdaptivePairSolver(**own, _adaptive=rule, _rungs=tuple(rungs),
                              _size_map=np.zeros(solver.shape, dtype=np.uint16),
                              _accepted_map=np.zeros(solver.shape, dtype=bool))


# ------------------------------------------------------------------ after the dense solve (the frame loop's hook)
def unwrap(solver):
    """The pair solver under the views that forward every attribute to it and keep it as `_solver` (T8-SEED's
    `guide.Predicted` and `seed_doubt.Lenient`), so a view of an `AdaptivePairSolver` is finished and judged as one
    (unit MERGE3A: under the robust profile the predicted first warp wrapped every pair after the first, and RQ5's
    marks were silently not set there)."""
    while not isinstance(solver, PairSolver) and getattr(solver, "_solver", None) is not None:
        solver = solver._solver
    return solver


def finish(solver, sol: DenseSolution, idx, n_points: int, items: list) -> DenseSolution:
    """The solution after `dense.solve_dense` and before `field._scatter`; the frame's item is appended to `items`.
    A plain solver: `sol` itself and the item None. Else flags ADAPTED_SUBSET and KEPT_LOW_QUALITY are set, the kept
    points become CONVERGED with their sigma scaled (module docstring), and the item holds, over all `n_points` of
    the run (`idx`: the points solved in this pair), "size" uint16 (0: not solved), "kept" bool, "factor" float64 (the
    sigma factor of a kept point, else NaN), and "rules", the acceptance rule of every size."""
    solver = unwrap(solver)
    if not isinstance(solver, AdaptivePairSolver):
        items.append(None)
        return sol
    rule, b = solver._adaptive, sol.batch
    size = solver.sizes_of(b)
    keep = np.zeros(b.n, dtype=bool)
    if rule.keep_low_quality:
        with np.errstate(invalid="ignore"):
            keep = (b.exit_reason == _OK) & (b.status == _REJECTED) & (b.zncc >= rule.keep_zncc_min)
    flags = np.array(sol.flags, dtype=np.uint16, copy=True)
    flags[size > solver.geometry.size] |= np.uint16(Flag.ADAPTED_SUBSET)
    flags[keep] |= np.uint16(Flag.KEPT_LOW_QUALITY)
    factor = np.full(b.n, np.nan)
    batch = b
    if keep.any():
        ratio = np.where(np.isfinite(b.znssd_ratio), b.znssd_ratio, 1.0)
        factor[keep] = np.sqrt(np.maximum(1.0, ratio[keep]))
        f1 = np.where(keep, factor, 1.0)
        batch = dataclasses.replace(
            b, status=np.where(keep, _OK, b.status).astype(np.int8), sigma_u=b.sigma_u * f1, sigma_v=b.sigma_v * f1,
            cov_uv=b.cov_uv * f1 ** 2,
            gradient_cov=b.gradient_cov * (f1 ** 2)[:, None, None] if b.gradient_cov.shape[1] else b.gradient_cov)
    out = sol if np.array_equal(flags, sol.flags) and batch is b else dataclasses.replace(sol, batch=batch, flags=flags)

    def full(value, fill, dtype):
        a = np.full(n_points, fill, dtype=dtype)
        a[np.asarray(idx)] = value
        return a
    items.append({"size": full(size, 0, np.uint16), "kept": full(keep, False, np.bool_),
                  "factor": full(factor, np.nan, np.float64), "rules": solver.rules})
    return out


def _frozen(a: np.ndarray) -> np.ndarray:
    a.setflags(write=False)
    return a


def with_block(result, settings: AnalysisSettings, items: list):
    """`result` with blocks["adaptive_subset"] (kdic-adaptive-subset/1) and its sentence in labels.warnings when the
    settings ask for adaptive subsets and every frame gave an item (`finish`); else unchanged."""
    rule = settings.subset.adaptive
    if rule is None or not items or any(it is None for it in items):
        return result
    s0 = int(settings.subset.size)
    size = _frozen(np.stack([it["size"] for it in items]))
    kept = _frozen(np.stack([it["kept"] for it in items]))
    factor = _frozen(np.stack([it["factor"] for it in items]))
    adapted = size > s0
    sizes = rule.sizes(s0)
    counts = {"solved": int(np.count_nonzero(size)), "adapted": int(np.count_nonzero(adapted)),
              "kept_low_quality": int(np.count_nonzero(kept)),
              "by_size_px": {str(s): int(np.count_nonzero(size == s)) for s in sizes}}
    block = {"schema": SCHEMA, "rule": dataclasses.asdict(rule), "subset_size_px": s0, "sizes_px": list(sizes),
             "fallback_noise_fraction": FALLBACK_NOISE_FRACTION, "sigma_scaling": SIGMA_SCALING,
             "acceptance_by_size_px": items[0]["rules"], "counts": counts,
             "per_frame": [{"adapted": int(np.count_nonzero(a)), "kept_low_quality": int(np.count_nonzero(k))}
                           for a, k in zip(adapted, kept)],
             "subset_size": size, "kept_low_quality": kept, "sigma_factor": factor}
    notes = []
    if counts["adapted"]:
        notes.append(f"adaptive subsets (GPG row A6): {counts['adapted']} of {counts['solved']} point solutions used a "
                     f"subset larger than the {s0} px of the settings, up to {int(size.max())} px (flag "
                     "ADAPTED_SUBSET; the size per point is in blocks['adaptive_subset'] and adaptive_subset.npz); "
                     "their spatial resolution is that larger subset's")
    if counts["kept_low_quality"]:
        notes.append(f"low-quality points kept: {counts['kept_low_quality']} point solutions converged but failed the "
                     f"acceptance at every subset size and are reported with flag KEPT_LOW_QUALITY (ZNCC >= "
                     f"{rule.keep_zncc_min}); {SIGMA_SCALING}; treat them as doubtful")
    labels = dict(result.blocks.get("labels") or {})
    labels["warnings"] = list(labels.get("warnings") or []) + notes
    return dataclasses.replace(result, blocks={**result.blocks, "adaptive_subset": block, "labels": labels})


def write_sidecar(root, result) -> list[str]:
    """Write adaptive_subset.npz (subset_size uint16 (F, P), kept_low_quality bool (F, P), sigma_factor float64
    (F, P), meta_json) into the run folder `root` when the result holds the block; the file names written."""
    block = result.blocks.get("adaptive_subset")
    if block is None:
        return []
    meta = {k: v for k, v in block.items() if k not in ("subset_size", "kept_low_quality", "sigma_factor")}
    meta["result_digest"] = result.blocks.get("result_digest")
    save_npz(Path(root) / SIDECAR, {"subset_size": block["subset_size"], "kept_low_quality": block["kept_low_quality"],
                                    "sigma_factor": block["sigma_factor"],
                                    "meta_json": np.array(json.dumps(meta, sort_keys=True))})
    return [SIDECAR]
