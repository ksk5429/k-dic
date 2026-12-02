"""Seeding's rescue search: trial stretches and the motion-predicted shape for the seed's first guess (TRAIN8 unit
T8-SEED items (a) and (b); D-166, D-166a; KR-042, KR-043, KR-216).

Provenance: written by the TRAIN8 unit T8-SEED builder from plans/train8/TRAIN8_PLAN.md 2.2 and the measurements of
R8-DATA (11 Nov 2026: the dog-bone's 2 to 4 mm step is 52-117 px with a 15.6 % strain increment) at specification
level; the FFT form of the search is `core.seed_search`'s (Lewis 1995). No third-party code.

Why. `core.seed` searches the whole image, so a large step alone loses nothing (KR-043). What a large step breaks is
the shape: the search rotates its window but never stretches it. On fine dots a 15 % stretch across an 81 px window
leaves the unstretched match at ZNCC 0.2-0.3, the solver stops at its iteration limit, and the frame has no seed.

What. Only with `Seeding.rescue` (a `SeedRescue`; None by default, so the default settings never reach this module),
and only after `core.seed`'s own tiers, feature fallback and neighbours gave no accepted unique seed. The first
`rescue.candidates` candidates of the component are then searched once more, each with these trial shapes F of the
reference window (t(e) = f(X + F^-1 e): the window as the current image would show it under F):
- the predicted shape, when the run knows one: the previous increment, extrapolated (`core.guide.Motion`), at that
  node (item (b));
- the stretches (item (a)): R(angle) diag(1 + exx, 1 + eyy) with one axial strain of +-`rescue.stretches` along y,
  then along x, at the rotations 0, +`rescue.rotation_deg`, -`rescue.rotation_deg`, in that order from the smallest
  strain (`shapes`).
The trial with the highest FFT-ZNCC peak wins (ties keep the earlier trial); its integer peak and its shape are the
affine6 first warp, refined and accepted by the run's own solver exactly as an ordinary seed, with the same uniqueness
and second-match rules (the runner-up of the winning trial is refined from the same shape). So a rescued seed is a
measurement like any other; it is a `RescuedSeed`, which records the trial that found it (`trial`, `predicted`) for
the result's guide block and the frame's note. One difference: a rescue attempt that is accepted but refused as
ambiguous counts as failed and raises nothing (`with_rescue`). The lateral contraction is left to the solver: at
20 % axial strain and nu 0.45 it is 9 %, about 1.4 px at the edge of a 31 px window. Cost: at most `candidates` x
(1 + 36) FFT trials per component of a frame that would otherwise have no seed.

A seed that is still refused, and only by the noise rule, is the subject of `core.seed_doubt` (item (c)).
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass

import numpy as np

from kdic.core import seed_search as ss
from kdic.core.fieldtypes import Seed, raise_if_cancelled
from kdic.image.bspline import BSplineImage
from kdic.settings_solve import AMBIGUITY_RATIO

_EYE = np.eye(2)


@dataclass(frozen=True, eq=False)
class RescuedSeed(Seed):
    """A `Seed` found by the rescue (`Seeding.rescue`). trial: the 2 x 2 trial shape F that won the search, as nested
    tuples, () when the seed came from an ordinary attempt; predicted: that shape was the motion prediction;
    doubtful: only the noise rule refused the seed and it is kept (`core.seed_doubt`)."""

    trial: tuple = ()
    predicted: bool = False
    doubtful: bool = False
    after_ambiguous: bool = False       # MERGE3A: found after an ordinary search that gave only ambiguous seeds


def doc(seed: Seed) -> dict:
    """The items a rescued seed adds to its entry of the result's guide block; {} for an ordinary seed."""
    out = {}
    if getattr(seed, "trial", ()):
        out["trial"] = [list(row) for row in seed.trial]
    for name in ("predicted", "doubtful", "after_ambiguous"):
        if getattr(seed, name, False):
            out[name] = True
    return out


def after(seed: Seed, ambiguous: list) -> Seed:
    """The seed `core.seed` returns: `seed` itself, or, when it is a rescued seed and the ordinary search before it
    gave only ambiguous seeds (`ambiguous`: their uniqueness), the same seed marked after_ambiguous and reported
    ambiguous (unit MERGE3A; lead ruling 11 and the lead's answer of 12 Nov 2026 09:33: a unique match under a trial
    stretch does not tell which of the look-alike places is right). Its points carry SEED_DOUBTFUL
    (`seed_doubt.flagged`), and the robust run judges its photo as an ambiguous one (`robust.ambiguity`)."""
    if not ambiguous or not getattr(seed, "trial", ()):
        return seed
    return dataclasses.replace(seed, ambiguous=True, after_ambiguous=True)


def _rotation(angle_deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))
    return np.array([[c, -s], [s, c]])


def shapes(rescue) -> tuple[np.ndarray, ...]:
    """The trial stretches of `rescue` (module docstring): strain ascending; along y, then x; +, then -; rotation 0,
    +, -. () without stretches."""
    angles = (0.0,) if rescue.rotation_deg == 0.0 else (0.0, rescue.rotation_deg, -rescue.rotation_deg)
    out = []
    for e in rescue.stretches:
        for axis in (1, 0):
            for sign in (1.0, -1.0):
                stretch = np.eye(2)
                stretch[axis, axis] = 1.0 + sign * e
                out += [stretch if a == 0.0 else _rotation(a) @ stretch for a in angles]
    return tuple(out)


def template(reference, x: int, y: int, size: int, f, degree: int = 5) -> np.ndarray:
    """The S x S reference subset at integer (x, y) seen under the deformation gradient f: t(e) = f_ref(X + f^-1 e)
    for the subset offsets e in current-image coordinates. f = I takes the pixels as they are; any other f evaluates
    S5's B-spline on a local patch, as `seed_search.template` does for a rotation (a search template, not a
    measurement)."""
    img = np.asarray(reference, dtype=np.float64)
    half = size // 2
    f = np.asarray(f, dtype=np.float64)
    if np.array_equal(f, _EYE):
        return img[y - half:y + half + 1, x - half:x + half + 1].copy()
    inv = np.linalg.inv(f)
    ey, ex = np.mgrid[-half:half + 1, -half:half + 1].astype(np.float64)
    px, py = inv[0, 0] * ex + inv[0, 1] * ey, inv[1, 0] * ex + inv[1, 1] * ey
    reach = math.ceil(max(float(np.abs(px).max()), float(np.abs(py).max()))) + degree + ss.PATCH_MARGIN
    h, w = img.shape
    y0, y1, x0, x1 = max(y - reach, 0), min(y + reach + 1, h), max(x - reach, 0), min(x + reach + 1, w)
    spline = BSplineImage.from_image(img[y0:y1, x0:x1], degree)
    return spline.values(x - x0 + px, y - y0 + py)


def search(image: ss.SearchImage, reference, x: int, y: int, size: int, trial_shapes, *, degree: int = 5,
           cancel=None) -> tuple[ss.Match, np.ndarray]:
    """(match, f): the best integer match of the reference subset at (x, y) over the trial shapes, and the shape that
    gave it; a later trial replaces the best only when it is strictly higher. `Match.angle_deg` is the polar rotation
    of f, `Match.second` the runner-up window of the winning trial. `cancel` is checked before every trial."""
    half = size // 2
    best = None
    for f in trial_shapes:
        raise_if_cancelled(cancel)
        zmap = image.zncc_map(template(reference, x, y, size, f, degree))
        iy, ix, z, u = ss.peak(zmap, half)
        if best is None or z > best[0].zncc:
            nxt = ss.runner_up(zmap, iy, ix, half) if z > 0 else None
            second = None if nxt is None else (nxt[1] + half, nxt[0] + half)
            angle = math.degrees(math.atan2(f[1, 0] - f[0, 1], f[0, 0] + f[1, 1]))
            best = (ss.Match(ix + half, iy + half, angle, z, u, second), np.asarray(f, dtype=np.float64))
    if best is None:
        raise ValueError("no trial shape to search")
    return best


def first_q(place: tuple[int, int], centre: tuple[int, int], at: tuple[int, int], f, scale: float) -> np.ndarray:
    """The scaled affine6 first warp at node `at` of the integer match `place` of the window centred at `centre`,
    under the shape f: d(x) = (place - centre) + (f - I)(x - centre), gradient f - I."""
    g = np.asarray(f, dtype=np.float64) - _EYE
    dx, dy = float(at[0] - centre[0]), float(at[1] - centre[1])
    u = float(place[0] - centre[0]) + g[0, 0] * dx + g[0, 1] * dy
    v = float(place[1] - centre[1]) + g[1, 0] * dx + g[1, 1] * dy
    return np.array([u, scale * g[0, 0], scale * g[0, 1], v, scale * g[1, 0], scale * g[1, 1]], dtype=np.float64)


def shape_of(q, scale: float) -> np.ndarray:
    """The deformation gradient F = I + grad u of a scaled affine6 warp."""
    q = np.asarray(q, dtype=np.float64)
    return _EYE + np.array([[q[1], q[2]], [q[4], q[5]]]) / scale


def _predicted(ctx, node: int) -> np.ndarray | None:
    """The motion-predicted shape at `node` (`core.guide.Motion`), None when the run knows none there or
    `rescue.predict` is off. A shape that is not a proper deformation (determinant <= 0) is not tried."""
    first = getattr(ctx.solver, "first_warp", None) if ctx.seeding.rescue.predict else None
    if first is None or not bool(first[1][node]):
        return None
    f = shape_of(first[0][node], ctx.solver.geometry.scale)
    return f if np.all(np.isfinite(f)) and np.linalg.det(f) > 0 else None


def with_rescue(plain, ctx, nodes, comp: int, tiers, cancel):
    """`plain`'s attempts (core.seed's own, unchanged), then, with `Seeding.rescue`, the rescue attempts of the
    component's first candidates: the same (seed, accepted by the solver, second-match distance) items. A generator,
    so the rescue runs only when the caller found no seed among the plain attempts. A rescue attempt the solver
    accepts but whose match the settings refuse as ambiguous is given as not accepted: it is not used and it raises
    no `AmbiguousSeed` (lead ruling 11 names the ordinary search's seeds), so the rescue never stops a run that
    would have gone on without it."""
    yield from plain
    rescue = ctx.seeding.rescue
    if rescue is None:
        return
    trial = shapes(rescue)
    for node in [k for tier in tiers for k in tier][:rescue.candidates]:
        predicted = _predicted(ctx, node)
        mine = trial if predicted is None else (predicted,) + trial
        if mine:
            found, accepted, rival = attempt(ctx, nodes, node, comp, mine, predicted is not None, cancel)
            yield found, accepted and not found.refused, rival     # accepted but ambiguous: failed, no refusal raised


def attempt(ctx, nodes, node: int, comp: int, trial_shapes, has_prediction: bool,
            cancel) -> tuple[Seed, bool, float | None]:
    """One rescue attempt at `node`: `core.seed._attempt` with trial shapes in place of trial rotations (the same
    refinement, acceptance, uniqueness flag, second match and refusal rules)."""
    from kdic.core import seed  # noqa: PLC0415  (core.seed imports this module)
    solver = ctx.solver
    x, y = int(nodes.xs[node]), int(nodes.ys[node])
    centre = seed._centre(ctx, x, y)
    match, f = search(ctx.image, solver.pair.reference, centre[0], centre[1], ctx.window, trial_shapes,
                      degree=solver.pair.degree, cancel=cancel)
    scale = solver.geometry.scale
    raise_if_cancelled(cancel)
    batch = solver.solve(np.array([float(x)]), np.array([float(y)]),
                         first_q((match.x, match.y), centre, (x, y), f, scale)[None, :], guide=True)
    q = np.asarray(batch.q[0], dtype=np.float64)
    angle = ss.warp_angle_deg(q, scale)
    accepted = bool(batch.accepted[0])
    ambiguous = match.uniqueness < ctx.flag
    rival = second_match(ctx, (x, y), centre, q, match.second, f, cancel) if accepted and not ambiguous else None
    refused = not accepted or (ctx.refuse is not None and (match.uniqueness < ctx.refuse or
                                                           (rival is not None and ctx.refuse >= AMBIGUITY_RATIO)))
    won = has_prediction and np.array_equal(f, trial_shapes[0])
    return RescuedSeed(node, q, float(batch.zncc[0]), match.uniqueness, match.angle_deg if math.isnan(angle) else
                       angle, "fft_zncc", comp, bool(ambiguous or rival is not None), bool(refused),
                       trial=tuple(tuple(float(v) for v in row) for row in f), predicted=bool(won)), accepted, rival


def second_match(ctx, at: tuple[int, int], centre: tuple[int, int], q: np.ndarray, second, f, cancel,
                 passes=None) -> float | None:
    """`core.seed._second_match` for a shaped trial: the runner-up window `second` of the winning trial, refined from
    the shape f at node `at`; the Chebyshev distance (px) of the refined translations when it also passes (the
    solver's acceptance, or `passes(batch)` when given) outside the S x S footprint of the seed, else None (CW-3)."""
    if second is None:
        return None
    raise_if_cancelled(cancel)
    x, y = at
    q0 = first_q(second, centre, at, f, ctx.solver.geometry.scale)
    batch = ctx.solver.solve(np.array([float(x)]), np.array([float(y)]), q0[None, :], guide=True)
    if not bool((batch.accepted if passes is None else passes(batch))[0]):
        return None
    other = np.asarray(batch.q[0], dtype=np.float64)
    distance = max(abs(float(other[0] - q[0])), abs(float(other[3] - q[3])))
    return distance if distance > ctx.size // 2 else None
