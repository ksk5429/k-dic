"""Reference strategies of Lab Release 1.0: single and incremental, composition to frame 0, sigma accumulation, lost
tracks (plan S7; KR-050 (b) (d), KR-051 (a) (b), KR-101 (a); ARCH 6 row 14).

Provenance: written by the S7 interface builder (step I0) and the S7 track C builder from plans/S7_LAB_TRACKS.md
sections 1-2 and KDIC_ARCHITECTURE.md 4.4 (specification level); no third-party code. A field or signature change is
the lead's, announced by notes file (kdic/tests/test_s7_interfaces.py pins them).

Rules (S7_LAB_TRACKS 2). Single reference: each pair (0, k) is seeded and guided on its own. Incremental: pair
(k - 1, k) uses the frame-0 guide nodes moved by their own track (the ROI applies in frame 0 only; later pairs check
the image bounds, a recorded Lab limitation), the same `find_seeds`, dense subsets centred at rint(X + d_{k-1}) with
the warp evaluated at the offset o = X + d_{k-1} - centre; d_k = d_{k-1} + W_inc(o), F_0k = F_inc(o) F_0,k-1,
sigma_acc^2 = sum of sigma_j^2 (cov summed); a point not accepted at frame j is NOT_REACHED with NaN from frame j + 1,
with no prior carried. Plan S7b track R2 builds the partitioned (periodic and automatic) and leapfrog references
and the averaged reference on the general frame loop (`core.reference_schedule`, `core.frame_loop`; `pair_plan`
gives their pairs); refused, not in this build: `Reference.single(frame)` with frame != 0 (the app passes the chosen
reference as frame 0, D-64e).

Composition is plain float64 arithmetic in a fixed order (the 2 x 2 product written out, no BLAS; ARCH 6.3), so a
track does not depend on the thread count. W_inc and its gradient are evaluated from the true-derivative parameters
(Taylor's 1/2 convention, KR-022) at the offsets in px.
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from kdic.core import compat, gradient_cov
from kdic.core.fieldtypes import GuideNodes, frozen_array
from kdic.core.subset import subset_inside
from kdic.status import CHAIN_FLAGS

if TYPE_CHECKING:
    from kdic.core.basis import Basis
    from kdic.core.fieldtypes import SolvedBatch
    from kdic.core.subset import SubsetGeometry
    from kdic.settings import AnalysisSettings, Reference


@dataclass(frozen=True, eq=False)
class Track:
    """The state of P material points (reference coordinates X, Y of frame 0) after the latest frame.

    u, v (P,) f8: total Lagrangian displacement from image 0 (px); F (P, 2, 2) f8: the deformation gradient F_0k
    (single reference: I + the shape-function gradient); var_u, var_v (px^2), cov_uv (px^2) (P,) f8: the accumulated
    predicted variances (KR-051 (a)); alive (P,) bool: accepted at every frame so far; lost_at (P,) i8: the frame at
    which the point was first not accepted, -1 while alive (the `reference` block's lost_at_frame); gradient_cov
    (P, 6, 6) f8 or None: the accumulated WG block, summed like var_u (an upper bound, ruling 10; A-H1); marks (P,)
    u2 or None: the `status.CHAIN_FLAGS` bits the point's chain has collected (`chain_marks`, T8-DISC).
    """

    u: np.ndarray
    v: np.ndarray
    F: np.ndarray
    var_u: np.ndarray
    var_v: np.ndarray
    cov_uv: np.ndarray
    alive: np.ndarray
    lost_at: np.ndarray
    gradient_cov: np.ndarray | None = None
    marks: np.ndarray | None = None

    def __post_init__(self) -> None:
        put = lambda name, dtype, shape, kinds=None: object.__setattr__(  # noqa: E731
            self, name, frozen_array(name, getattr(self, name), dtype, shape, kinds))
        put("u", np.float64, (None,))
        p = self.u.shape[0]
        for name in ("v", "var_u", "var_v", "cov_uv"):
            put(name, np.float64, (p,))
        put("F", np.float64, (p, 2, 2))
        put("alive", np.bool_, (p,), "b")
        put("lost_at", np.int64, (p,), "iu")
        if self.gradient_cov is not None:
            put("gradient_cov", np.float64, (p, 6, 6))
        if self.marks is not None:
            put("marks", np.uint16, (p,), "iu")


def initial_track(p: int) -> Track:
    """The track of P points at frame 0: no displacement, F = I, no variance, every point alive, no chain mark."""
    z = np.zeros(p)
    return Track(u=z, v=z, F=np.broadcast_to(np.eye(2), (p, 2, 2)), var_u=z, var_v=z, cov_uv=z,
                 alive=np.ones(p, dtype=bool), lost_at=np.full(p, -1, dtype=np.int64), marks=None)


# ------------------------------------------------------------------ the Lab Release 1.0 scope
def _reference_refusal(reference: Reference) -> str | None:
    from kdic.core import reference_schedule  # noqa: PLC0415  (plan S7b I0: it imports this module)
    why = reference_schedule.refusal(reference)          # None: every reference of KR-050 and KR-052 is built (R2)
    if why is not None:
        return why
    if reference.mode == "single" and reference.frame != 0:
        return (f"reference image (GPG row A3): single(frame {reference.frame}) is refused, because the reference "
                "image you choose is passed to the engine as frame 0 (D-64e); a fixed reference other than frame 0 "
                "is not in this build; fix: put the chosen reference image first and use single(frame 0)")
    return None


def scope_refusals(settings: AnalysisSettings) -> list[str]:
    """The settings this build refuses before a run, each with its rule, cause and fix (spec 002 FR-018)."""
    out = []
    why = _reference_refusal(settings.reference)
    if why is not None:
        out.append(why)
    out += compat.scope_refusals(settings)                   # track X (KR-140)
    if settings.points.kind == "points":
        bad = [(x, y) for x, y in settings.points.coords if not (float(x).is_integer() and float(y).is_integer())]
        if bad:
            out.append(f"points (GPG row A7): {len(bad)} of {len(settings.points.coords)} points are not at integer "
                       f"pixel centres (first {bad[0]}); non-integer points are not in this build; fix: give integer "
                       "x, y (0-based, integer at the pixel centre)")
    most = math.ceil(settings.subset.size / 2)
    if settings.guide_step > most:                           # lead ruling 79 (c), CF-2
        out.append(f"guide step (KR-041): the explicit step {settings.guide_step} px is above ceil(S / 2) = {most} px "
                   f"for S = {settings.subset.size}, so neighbouring guide subsets may not overlap and one seed could "
                   f"carry across a gap in the ROI; KR-041 allows a denser explicit step only; fix: use \"auto\" or a "
                   f"step of at most {most} px")
    return out


def pair_plan(n_images: int, reference: Reference) -> tuple[tuple[int, int], ...]:
    """The (current, reference) image pairs of a run, in frame order: single ((k, 0) for k = 1..N-1), incremental
    ((k, k - 1)), periodic, leapfrog and the automatic update's plan before any firing, with an averaged reference's
    index 0 the average of the first `average_n` images (`core.reference_schedule.pairs_for`, plan S7b rules 4-5).
    Raises ValueError for fewer than two images and, "not in this build", for `single(frame != 0)`."""
    if isinstance(n_images, bool) or not isinstance(n_images, (int, np.integer)) or n_images < 2:
        raise ValueError(f"a run needs at least two images (the reference and one deformed image), got {n_images!r}")
    why = _reference_refusal(reference)
    if why is not None:
        raise ValueError(why)
    from kdic.core import reference_schedule  # noqa: PLC0415  (plan S7b I0: it imports this module)
    return reference_schedule.pairs_for(reference, int(n_images))


# ------------------------------------------------------------------ incremental composition
def centres(X, Y, track: Track) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(cx, cy, ox, oy) for the next incremental pair: integer subset centres cx = rint(X + u), cy = rint(Y + v) in
    the previous image, and the offsets ox = X + u - cx, oy = Y + v - cy (|ox|, |oy| <= 0.5). NaN for lost points."""
    big_x, big_y = np.asarray(X, dtype=np.float64), np.asarray(Y, dtype=np.float64)
    if big_x.shape != track.u.shape or big_y.shape != track.u.shape:
        raise ValueError(f"X and Y must hold the track's {track.u.shape[0]} points")
    sx, sy = big_x + track.u, big_y + track.v
    cx, cy = np.rint(sx), np.rint(sy)
    return cx, cy, sx - cx, sy - cy


def increment_at(params: np.ndarray, ox, oy, basis: Basis) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(du, dv, grad) of true-derivative parameters (n, n_p) at offsets (ox, oy) px from the subset centres: the
    displacement W_inc(o) and its gradient (n, 2, 2) = [[du/dx, du/dy], [dv/dx, dv/dy]] at o."""
    m = basis.n_mono
    p = np.asarray(params, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != basis.n_params:
        raise ValueError(f"{basis.family} parameters must have shape (n, {basis.n_params}), got {p.shape}")
    ox, oy = np.asarray(ox, dtype=np.float64), np.asarray(oy, dtype=np.float64)
    n = p.shape[0]
    du, dv = np.zeros(n), np.zeros(n)
    grad = np.zeros((n, 2, 2))
    for k in range(m):
        a, b, c = int(basis.mono_ex[k]), int(basis.mono_ey[k]), float(basis.mono_coef[k])
        phi = c * ox ** a * oy ** b
        du, dv = du + p[:, k] * phi, dv + p[:, m + k] * phi
        if a:
            dphi = c * a * ox ** (a - 1) * oy ** b
            grad[:, 0, 0] += p[:, k] * dphi
            grad[:, 1, 0] += p[:, m + k] * dphi
        if b:
            dphi = c * b * ox ** a * oy ** (b - 1)
            grad[:, 0, 1] += p[:, k] * dphi
            grad[:, 1, 1] += p[:, m + k] * dphi
    return du, dv, grad


def _product(f_inc: np.ndarray, f_prev: np.ndarray) -> np.ndarray:
    """f_inc @ f_prev for stacks of 2 x 2 matrices, written out (one fixed operation order, no BLAS)."""
    out = np.empty_like(f_prev)
    for i in range(2):
        for j in range(2):
            out[:, i, j] = f_inc[:, i, 0] * f_prev[:, 0, j] + f_inc[:, i, 1] * f_prev[:, 1, j]
    return out


def compose(track: Track, sol: SolvedBatch, ox, oy, basis: Basis, frame: int) -> Track:
    """The track after pair (frame - 1, frame): d_k = d_{k-1} + W_inc(o), F_0k = F_inc(o) F_0,k-1, variances summed;
    points not accepted in `sol` become not alive with lost_at = frame. `sol` holds the pair's solution at the
    track's points in track order (true-derivative `params`; for the guide-node track, built by track C from the
    guide); `basis` evaluates W_inc and F_inc at the offsets (ox, oy)."""
    p = track.u.shape[0]
    if sol.n != p:
        raise ValueError(f"the pair solution holds {sol.n} points, the track {p} points")
    du, dv, grad = increment_at(sol.params, ox, oy, basis)
    if du.shape != (p,):
        raise ValueError(f"ox and oy must hold the track's {p} points")
    f_inc = grad + np.eye(2)[None]
    ok = track.alive & sol.accepted
    nan = lambda a: np.where(ok if a.ndim == 1 else ok[:, None, None], a, np.nan)  # noqa: E731
    return Track(u=nan(track.u + du), v=nan(track.v + dv), F=nan(_product(f_inc, track.F)),
                 var_u=nan(track.var_u + sol.sigma_u ** 2), var_v=nan(track.var_v + sol.sigma_v ** 2),
                 cov_uv=nan(track.cov_uv + sol.cov_uv), alive=ok,
                 lost_at=np.where(track.alive & ~sol.accepted, frame, track.lost_at),
                 gradient_cov=_block(gradient_cov.compose(track.gradient_cov, sol.gradient_cov), nan),
                 marks=track.marks)


def _block(value, nan):
    return None if value is None else nan(value)


def chain_marks(track: Track, flags) -> tuple[Track, np.ndarray]:
    """(track, flags) after a chained frame: an alive point's marks are the `status.CHAIN_FLAGS` bits of its chain so
    far (those of the track it was composed from, which `compose` carries, and of this frame's `flags`), and its
    flags carry them, so a total that holds a marked increment is marked at every later frame (T8-DISC, D-167c);
    a point not alive holds none. Under the strict profile no flag holds such a bit and nothing changes."""
    flags = np.asarray(flags, dtype=np.uint16)
    before = np.zeros(flags.shape, np.uint16) if track.marks is None else track.marks
    marks = np.where(track.alive, (before | flags) & np.uint16(CHAIN_FLAGS), 0).astype(np.uint16)
    return dataclasses.replace(track, marks=marks), (flags | marks).astype(np.uint16)


def moved_nodes(nodes0: GuideNodes, track_g: Track, shape: tuple[int, int], geometry: SubsetGeometry) -> GuideNodes:
    """Incremental mode: the frame-0 guide nodes moved by their own track into image k - 1 (centres
    rint(X + d_{k-1})), valid where alive and the moved subset lies inside the image; neighbours and components as in
    frame 0. An invalid node keeps its frame-0 position (it is never seeded or solved)."""
    cx, cy, _, _ = centres(nodes0.xs, nodes0.ys, track_g)
    alive = track_g.alive & nodes0.valid
    x = np.where(alive, cx, nodes0.xs)
    y = np.where(alive, cy, nodes0.ys)
    valid = alive & subset_inside(geometry, x, y, shape)
    return GuideNodes(xs=np.where(valid, x, nodes0.xs).astype(np.int64),
                      ys=np.where(valid, y, nodes0.ys).astype(np.int64), neighbours=nodes0.neighbours,
                      material=nodes0.material, component=nodes0.component, valid=valid)
