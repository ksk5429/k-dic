"""Post-processing flags and the quality weight of a displacement point (RQ6; D-166, D-166e: a doubtful point is
kept with a flag and a stated uncertainty, never dropped in silence).

Provenance: written by the TRAIN8 RQ6 builder from D-166 to D-166e (53 DECISIONS.md) and KR-024, KR-075, KR-080;
no oracle or third-party code.

`PostFlag` is a second flag set, beside the record's `kdic.status.Flag`. A run's record is never rewritten, and an
outlier verdict, a display fill or a strain on an incomplete window are post-processing with stated parameters, so
their bits live in an array of their own (`post_flags`, uint16, per frame and point) whose names travel in every
output's metadata (`post_flag_bits`). No bit of `kdic.status.Flag` is taken or redefined here.

`point_quality` gives every point of a `DisplacementResult` a weight in [0, 1] for a least-squares fit:
- 0: the point has no measured value (status not CONVERGED, a non-finite u or v), or its record carries a bit of
  `status.STRAIN_EXCLUDED_FLAGS` that is not a doubt bit (`strain_excluded`), or it is an OUTLIER and outliers are
  excluded (the default);
- `DOUBT_WEIGHT` [prop]: a measured value whose record carries a doubt bit (`DOUBT_FLAGS`, `doubt_flags`: the
  register's warning marks but JUMP, plus LOW_ZNCC_INFO and DOUBTFUL, by the names the build's `Flag` or the run's
  own flag table defines; `doubt_mask`).
  A weight w stands for a variance 1 / w times a healthy point's, so 0.25 says "twice the standard deviation";
- times `DOUBT_WEIGHT` again for a measured value the outlier test could not judge (`unverified`: OUTLIER_UNTESTED,
  too few neighbours on both of its rings; TRAIN8 fix unit FIX-STRAIN, review RQ6R B1), so each reason for doubt
  halves the trust in its standard deviation;
- with per-point predicted sigma (sigma_u, sigma_v; KR-080): times min(1, (sigma_ref / sigma)^2), sigma_ref the
  frame's median over its measured points, so a point is never trusted more than a typical one.

KEPT_LOW_QUALITY (the robust profile's doubtful point, D-167b; TRAIN8 integration, unit RQ-MERGE2). The strict
strain (`metrology.strain.strain_points`) leaves such a point out through `status.STRAIN_EXCLUDED_FLAGS`, because its
windows are complete and carry no mark for a doubtful input (review RQ5R, B1). The robust fields are the product
that can say it: the point is MEASURED and DOUBTFUL (PostFlag.DOUBTFUL), it enters a strain fit with the doubt weight
and its own enlarged sigma, and every strain that used it carries STRAIN_DOUBTFUL_INPUT. Excluding it here too would
leave a frame whose kept points are all doubtful without any strain (measured on unit RQ8's own imperfect series:
0 of 70 strain nodes on two of four frames), against D-166 ("give results (displacement fields or strain fields)
even if raw data are bad or imperfect"). A strain-excluded bit that is not a doubt bit (a jump mark, D-167c: "stay
out of strain") keeps its point out of every fit and fill here as well.
"""
from __future__ import annotations

import enum
from dataclasses import dataclass

import numpy as np

import kdic.status as status_mod  # by full name: STRAIN_EXCLUDED_FLAGS is read at call time
from kdic.status import Flag, Status

# The doubt bits (TRAIN8 unit T8-READERS, lead ruling 251 (b)6; review T8-FLAGSR's MEDIUM 2): read from the register
# at call time, never a second list, so a warning mark added to `status.WARNING_FLAGS` is down-weighted here too. JUMP
# is a warning mark that no strain takes (D-167c: its point stays out of every fit and fill, `strain_excluded`);
# LOW_ZNCC_INFO is information but down-weighted; DOUBTFUL (PostFlag's name) counts where a run's own table names it.
# At lane/robust a5ec15bc this gives the by-name list it replaces, the same seven names (test_t8_readers_doubt_flags).
NOT_DOUBT = Flag.JUMP
EXTRA_DOUBT = Flag.LOW_ZNCC_INFO
DOUBT_WEIGHT = 0.25              # [prop] a doubtful value counts as one with twice the standard deviation


class PostFlag(enum.IntFlag):
    """Post-processing bits of one frame and point (uint16); a bit never changes or removes a measured value."""

    OUTLIER = 1                  # the normalised median test fired on u or v (post/outliers.py)
    OUTLIER_UNTESTED = 2         # a measured value with too few neighbours for a verdict
    INTERPOLATED = 4             # a display-only filled value (post/gapfill.py): not a measurement
    DOUBTFUL = 8                 # a measured value whose record carries a doubt bit (DOUBT_FLAGS)
    STRAIN_INCOMPLETE = 16       # robust strain: the window lacked one or more of its nodes
    STRAIN_NO_CENTRE = 32        # robust strain at a node with no usable displacement of its own
    STRAIN_ONE_SIDED = 64        # robust strain: no point on one side of the node along x or along y
    STRAIN_DOUBTFUL_INPUT = 128  # robust strain: the window used one or more doubtful points
    STRAIN_HIGH_UNCERTAINTY = 256  # robust strain: the stated enlargement factor is above its bound


def doubt_flags() -> tuple[str, ...]:
    """The names of the doubt bits, in bit order: `status.WARNING_FLAGS` but `NOT_DOUBT`, plus `EXTRA_DOUBT`, then
    PostFlag DOUBTFUL's name. `DOUBT_FLAGS` is this tuple, read at each access."""
    bits = (status_mod.WARNING_FLAGS & ~NOT_DOUBT) | EXTRA_DOUBT
    return tuple(b.name for b in sorted(Flag, key=int) if b & bits) + (PostFlag.DOUBTFUL.name,)


def __getattr__(name: str):
    if name == "DOUBT_FLAGS":            # derived from the register at each access (`doubt_flags`)
        return doubt_flags()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def post_flag_bits() -> dict[str, str]:
    """Bit index (as text) -> name, the form of `status.flag_bits` (OUTLIER is bit "0")."""
    return {str(int(f).bit_length() - 1): f.name for f in PostFlag}


def table_bits(flag_table) -> dict[int, str]:
    """{bit index: name} of a run's own flag table (`meta.flag_bits`: bit index as text -> name); an entry that is
    not a bit index 0 to 15 with a text name, or a table that is not a mapping, is left out (never raises)."""
    out = {}
    for index, name in (flag_table.items() if isinstance(flag_table, dict) else ()):
        try:
            i = int(index)
        except (TypeError, ValueError):
            continue
        if 0 <= i < 16 and isinstance(name, str):
            out[i] = name
    return out


def doubt_mask(flag_table=None) -> int:
    """The bits of `kdic.status.Flag` that mark a measured value as doubtful, by the names this build defines; with
    `flag_table` (the run's own `meta.flag_bits`) also every bit that table gives a name of `DOUBT_FLAGS`, so a
    doubt bit of the build that made the run (FIX-SEED's HIGH_UNCERTAINTY) counts although this build may not
    define it (TRAIN8 fix unit FIX-STRAIN2). The union: a name in either table never hides a doubt."""
    names = doubt_flags()
    mask = int(sum(int(Flag[name]) for name in names if name in Flag.__members__))
    return mask | int(sum(1 << i for i, name in table_bits(flag_table).items() if name in names))


@dataclass(frozen=True, eq=False)
class PointQuality:
    """(F, P) arrays: `weight` in [0, 1]; `usable` (weight > 0); `measured` (a value exists, outlier or not);
    `doubtful` (measured with a doubt bit); `basis`: the rule in words, for metadata."""

    weight: np.ndarray
    usable: np.ndarray
    measured: np.ndarray
    doubtful: np.ndarray
    basis: str


def _ro(a: np.ndarray) -> np.ndarray:
    a = np.array(a, copy=True)
    a.setflags(write=False)
    return a


def strain_excluded(result) -> np.ndarray:
    """(F, P) bool: the points whose record carries a bit of `status.STRAIN_EXCLUDED_FLAGS` that is not a doubt bit
    (module docstring): no input of a robust strain fit, of the outlier test or of the fill."""
    bits = int(status_mod.STRAIN_EXCLUDED_FLAGS) & ~doubt_mask()
    if not bits or result.flags is None:
        return np.zeros(np.shape(result.status), bool)
    return (np.asarray(result.flags).astype(np.int64) & bits) != 0


def measured_points(result) -> np.ndarray:
    """(F, P) bool: the points that carry a measured displacement the robust fields use: status CONVERGED, finite u
    and v, and no strain-excluded bit other than a doubt bit (`strain_excluded`). A KEPT_LOW_QUALITY point is
    measured (and doubtful)."""
    ok = (np.asarray(result.status) == Status.CONVERGED) & np.isfinite(result.u) & np.isfinite(result.v)
    return ok & ~strain_excluded(result)


def point_quality(result, *, outlier=None, use_sigma: bool = True, doubt_weight: float = DOUBT_WEIGHT,
                  unverified=None, flag_table=None) -> PointQuality:
    """The fit weight of every point of `result`. `outlier` (F, P) bool: points to exclude (weight 0); None excludes
    none. `unverified` (F, P) bool: points the outlier test could not judge (one more factor `doubt_weight`); None:
    none. `use_sigma=False` ignores the predicted sigma. `flag_table`: the run's own `meta.flag_bits` (`doubt_mask`)."""
    if not 0.0 < float(doubt_weight) <= 1.0:
        raise ValueError(f"doubt_weight must be in (0, 1], got {doubt_weight!r}")
    measured = measured_points(result)
    flags = np.zeros(measured.shape, np.int64) if result.flags is None else np.asarray(result.flags).astype(np.int64)
    doubtful = measured & ((flags & doubt_mask(flag_table)) != 0)
    weight = np.where(doubtful, float(doubt_weight), 1.0)
    named = set(Flag.__members__) | set(table_bits(flag_table).values())
    basis = (f"weight 1 for a measured point, {float(doubt_weight):g} [prop] with a doubt bit "
             f"({', '.join(n for n in doubt_flags() if n in named)})")
    if unverified is not None:
        weight = np.where(measured & np.asarray(unverified, dtype=bool), weight * float(doubt_weight), weight)
        basis += f"; times {float(doubt_weight):g} [prop] for a point with no outlier verdict (OUTLIER_UNTESTED)"
    if use_sigma and result.sigma_u is not None and result.sigma_v is not None:
        sigma = np.hypot(result.sigma_u, result.sigma_v)
        for k in range(sigma.shape[0]):
            good = measured[k] & np.isfinite(sigma[k]) & (sigma[k] > 0)
            if not good.any():
                continue
            ref = float(np.median(sigma[k][good]))
            weight[k][good] *= np.minimum(1.0, (ref / sigma[k][good]) ** 2)
        basis += "; times min(1, (frame median sigma / sigma)^2) from the predicted sigma_u, sigma_v"
    usable = measured.copy()
    if outlier is not None:
        usable &= ~np.asarray(outlier, dtype=bool)
        basis += "; 0 for an OUTLIER"
    weight = np.where(usable, weight, 0.0)
    return PointQuality(_ro(weight), _ro(usable), _ro(measured), _ro(doubtful), basis + "; 0 without a measured value")
