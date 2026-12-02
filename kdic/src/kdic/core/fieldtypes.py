"""Containers of the field engine shared by plan S7's tracks A, B and C (plans/S7_LAB_TRACKS.md 2; ARCH 4.5, 6.2).

Provenance: written by the S7 interface builder (step I0) from plans/S7_LAB_TRACKS.md section 2 and
KDIC_ARCHITECTURE.md 4.4-4.5 and 6.2 (specification level); no third-party code. Owner after I0: track B. A field or
signature change is the lead's, announced by notes file (kdic/tests/test_s7_interfaces.py pins them).

Every container is a frozen dataclass whose arrays are private read-only copies (immutability rule; ARCH 4.5).
Coordinates are 0-based px with integers at pixel centres, x right, y down (ARCH 4.4). `q` is in S6's scaled layout
(`core.icgn.RawSolution.q`: the parameter of order a + b carries the factor s^(a+b), s = the subset half-width in
px); `params` are true derivatives (Taylor's 1/2 convention, KR-022). Index arrays use -1 for "none".

Progress and cancel (spec 002 FR-019, SC-007). The public `progress` callable receives a `FieldProgress`; inside the
engine, `build_guide` and `solve_dense` call `progress(done, total)` for their own stage and the driver
(`core.field`) adds the frame and the stage. `cancel` is anything with `is_set() -> bool` (a `threading.Event`);
every stage calls `raise_if_cancelled` between its batches.

Input files (FR-018; S7 check 5, CW-5). The engine reads every input image file (the series, the ROI mask, a static
pair) through `read_input`: a file that cannot be opened or decoded is an `UnreadableImageError` naming the file,
never the reader's own exception (an OSError, OpenCV's cv2.error on an empty file, tifffile's struct.error on a TIFF
cut inside its header or its TiffFileError on a damaged IFD), so each caller states it as a refusal.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from kdic.io.heldout import HeldOutListError
from kdic.io.images import LoadedImage, UnsupportedImageError, read_image
from kdic.io.schema import result_digest
from kdic.status import Status

STAGES = ("seeding", "guide", "dense", "export")       # FieldProgress.stage, in run order
SEED_METHODS = ("fft_zncc", "orb", "akaze", "tm_sqdiff", "track")   # Seed.method (ARCH 6 row 12; track X: KR-140;
#                                                                     "track": `core.seed_track`, TRAIN8 T8-NS (a))
_INT, _BOOL = "iu", "b"                                 # accepted source dtype kinds of integer and boolean fields


class Cancelled(RuntimeError):
    """The caller's cancel token was set. Raised within one batch (SC-007); the run folder gets cancelled.json and no
    manifest, so it never looks complete (FR-019)."""


def raise_if_cancelled(cancel) -> None:
    """Raise `Cancelled` when `cancel` (None, or anything with `is_set()`) is set."""
    if cancel is not None and cancel.is_set():
        raise Cancelled("the analysis was cancelled by the caller")


class UnreadableImageError(ValueError):
    """An input image file that cannot be opened or decoded (module docstring, "Input files"). Fields: name (the file
    name), cause (what is wrong: empty, the error's type and text), fix; str() is the one-line refusal
    "<name>: the file cannot be read (<cause>); fix: <fix>"."""

    def __init__(self, path, error: BaseException) -> None:
        p = Path(path)
        self.name = p.name
        try:
            size = p.stat().st_size if p.is_file() else None
        except OSError:
            size = None
        text = " ".join(str(error).split()) or "no message"
        module, kind = type(error).__module__, type(error).__qualname__
        kind = kind if module == "builtins" else f"{module}.{kind}"
        if size == 0:
            self.cause = "the file is empty (0 bytes)"
        else:
            self.cause = f"{'' if size is None else f'{size} bytes; '}{kind}: {text}"
        if isinstance(error, PermissionError):
            self.fix = "close the program that holds it open, or give your account read access to it"
        elif isinstance(error, OSError):
            self.fix = "check the path: it must name an existing image file"
        elif isinstance(error, UnsupportedImageError):      # S5 refused it (a mask file; NW-1)
            self.fix = "save it again as a PNG or TIFF that K-DIC can read (or copy it again if it was cut short)"
        else:
            self.fix = "the file is empty or damaged (cut short): copy it again from its source"
        super().__init__(f"{self.name}: the file cannot be read ({self.cause}); fix: {self.fix}")


def read_input(path) -> LoadedImage:
    """`kdic.io.images.read_image(path)`; K-DIC's own refusal (a ValueError of a kdic class: an unsupported or
    held-back image) passes unchanged, and so does lane RAW's HeldOutListError (no image is opened without the list
    of held-back images; the checks state it once: S7 landing round, N5). Any other failure to open or decode the
    file, a decoder's own ValueError included (tifffile's TiffFileError on a damaged TIFF; S7 check 6, NW-1), is an
    `UnreadableImageError`."""
    try:
        return read_image(path)
    except ValueError as exc:
        if type(exc).__module__.startswith("kdic."):
            raise
        raise UnreadableImageError(path, exc) from exc
    except HeldOutListError:
        raise
    except Exception as exc:                # noqa: BLE001  the decoders raise many types on damaged files (CW-5)
        raise UnreadableImageError(path, exc) from exc


def frozen_array(name: str, value, dtype, shape: tuple, kinds: str | None = None) -> np.ndarray:
    """A read-only copy of `value` as `dtype` with `shape` (None = any length on that axis).

    `kinds` limits the source dtype kinds (integer and boolean fields: a float array is refused, never truncated),
    and a value that the cast would change is refused too.
    """
    src = np.asarray(value)
    if kinds is not None and src.size and src.dtype.kind not in kinds:
        raise TypeError(f"{name} must hold {'booleans' if kinds == _BOOL else 'integers'}, got dtype {src.dtype}")
    arr = np.array(src, dtype=dtype, copy=True)
    if kinds is not None and not np.array_equal(arr, src):
        raise ValueError(f"{name} holds values outside {np.dtype(dtype)}")
    if arr.ndim != len(shape) or any(s is not None and a != s for a, s in zip(arr.shape, shape)):
        want = "(" + ", ".join("any" if s is None else str(s) for s in shape) + ")"
        raise ValueError(f"{name} must have shape {want}, got {arr.shape}")
    arr.setflags(write=False)
    return arr


def _put(obj, name: str, dtype, shape: tuple, kinds: str | None = None) -> None:
    object.__setattr__(obj, name, frozen_array(name, getattr(obj, name), dtype, shape, kinds))


@dataclass(frozen=True, eq=False)
class SolvedBatch:
    """One `PairSolver.solve` call: n subsets of one image pair.

    xs, ys (n,) f8 integer-valued centres; q (n, n_p) f8 scaled and params (n, n_p) f8 true derivatives (n_p = 6 for
    the guide, the run's family otherwise); exit_reason (n,) i8 the solver's `Status` before acceptance; status (n,)
    i8 after the ARCH 6.1 acceptance (CONVERGED = converged and accepted, REJECTED_NOISE = failed the test); zncc,
    znssd_ratio (n,) f8; iterations (n,) i4; sigma_u, sigma_v (px) and cov_uv (px^2) (n,) f8, NaN unless the solve
    asked for the uncertainty (KR-080). Solver values of failed points are kept here (diagnostics); the reported
    result sets them to NaN (KR-024). r_t (n, 2) f8: S6.1's translation noise fraction (r_t_u, r_t_v) when the
    solver's kernels write it, else (n, 0), never None (the r_t carrier of S7b track D's hook commit, plan S7b rule 2;
    STAGE_B_SEAMS F5, F6; lead ruling 51 1.8 (d)'s form for an absent block). gradient_cov (n, 6, 6) f8: the WG block
    of the same covariance, kept only when the run's strain method is WG (A-H1, plan S8 rule 3), else (n, 0, 0) (None
    given; every field stays an array).
    """

    xs: np.ndarray
    ys: np.ndarray
    q: np.ndarray
    params: np.ndarray
    exit_reason: np.ndarray
    status: np.ndarray
    zncc: np.ndarray
    znssd_ratio: np.ndarray
    iterations: np.ndarray
    sigma_u: np.ndarray
    sigma_v: np.ndarray
    cov_uv: np.ndarray
    r_t: np.ndarray | None = None
    gradient_cov: np.ndarray | None = None

    def __post_init__(self) -> None:
        _put(self, "xs", np.float64, (None,))
        n = self.xs.shape[0]
        _put(self, "ys", np.float64, (n,))
        _put(self, "q", np.float64, (n, None))
        _put(self, "params", np.float64, (n, self.q.shape[1]))
        for name in ("exit_reason", "status"):
            _put(self, name, np.int8, (n,), _INT)
        _put(self, "iterations", np.int32, (n,), _INT)
        for name in ("zncc", "znssd_ratio", "sigma_u", "sigma_v", "cov_uv"):
            _put(self, name, np.float64, (n,))
        if self.r_t is None:
            object.__setattr__(self, "r_t", np.zeros((n, 0)))
        _put(self, "r_t", np.float64, (n, 2) if np.ndim(self.r_t) == 2 and np.shape(self.r_t)[1] else (n, 0))
        if self.gradient_cov is None:
            object.__setattr__(self, "gradient_cov", np.zeros((n, 0, 0)))
        k = np.shape(self.gradient_cov)[-1] if np.ndim(self.gradient_cov) == 3 else -1
        _put(self, "gradient_cov", np.float64, (n, 6, 6) if k else (n, 0, 0))

    @property
    def n(self) -> int:
        return int(self.xs.shape[0])

    @property
    def accepted(self) -> np.ndarray:
        """bool (n,): converged and accepted (status CONVERGED)."""
        out = self.status == Status.CONVERGED
        out.setflags(write=False)
        return out


@dataclass(frozen=True, eq=False)
class GuideNodes:
    """Guide lattice nodes of one image pair, row-major (ARCH 6.2; KR-040).

    xs, ys (n,) i8: integer centres at (i g, j g), anchored at the origin, in the pair's reference image, after them
    the off-lattice node of each supported part that holds no lattice position (`core.grid`; CF-1);
    neighbours (n, 4 | 8) i8: lattice neighbours (column order fixed by track A in core/grid.py), -1 = none;
    material (n,) bool: the node's frame-0 subset has full support in the image and the ROI (KR-027);
    component (n,) i8: the 4-connected ROI component of the node (0, 1, ...), -1 outside the material;
    valid (n,) bool: the node can be solved in this pair (material, and for nodes moved by an incremental track,
    the moved subset lies inside the image, S7_LAB_TRACKS 2). Only valid nodes are seeded or solved.
    """

    xs: np.ndarray
    ys: np.ndarray
    neighbours: np.ndarray
    material: np.ndarray
    component: np.ndarray
    valid: np.ndarray

    def __post_init__(self) -> None:
        _put(self, "xs", np.int64, (None,), _INT)
        n = self.xs.shape[0]
        _put(self, "ys", np.int64, (n,), _INT)
        _put(self, "neighbours", np.int64, (n, None), _INT)
        if self.neighbours.shape[1] not in (4, 8):
            raise ValueError(f"neighbours must have 4 or 8 columns, got {self.neighbours.shape[1]}")
        if self.neighbours.size and (self.neighbours.min() < -1 or self.neighbours.max() >= n):
            raise ValueError(f"neighbours must hold node indices 0..{n - 1} or -1")
        _put(self, "component", np.int64, (n,), _INT)
        for name in ("material", "valid"):
            _put(self, name, np.bool_, (n,), _BOOL)

    @property
    def n(self) -> int:
        return int(self.xs.shape[0])


@dataclass(frozen=True, eq=False)
class Seed:
    """The seed of one ROI component (KR-042, KR-043, KR-216; ARCH 6 row 12).

    node: index into the pair's `GuideNodes`; q (6,) f8: the refined affine6 warp, scaled (S6 layout); zncc of the
    refined seed; uniqueness: best / second-best FFT-ZNCC peak outside the S x S footprint (always reported,
    KR-216); angle_deg: the rotation of the refined warp, positive from +x towards +y (ARCH 4.4); method: one of
    SEED_METHODS; component: the ROI component it seeds; ambiguous: the uniqueness test could not separate the two
    peaks, or the refined runner-up also passes the acceptance (S7 check 3, CW-3; core/seed.py states the rule);
    refused: the seed failed the ARCH 6.1 acceptance or `Seeding.uniqueness_ratio`, so it starts no growth.
    """

    node: int
    q: np.ndarray
    zncc: float
    uniqueness: float
    angle_deg: float
    method: str
    component: int
    ambiguous: bool
    refused: bool

    def __post_init__(self) -> None:
        for name in ("node", "component"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                raise TypeError(f"Seed.{name} must be an int, got {value!r}")
            object.__setattr__(self, name, int(value))
        _put(self, "q", np.float64, (6,))                     # the guide family is affine6 (Propagation)
        for name in ("zncc", "uniqueness", "angle_deg"):
            object.__setattr__(self, name, float(getattr(self, name)))
        if self.method not in SEED_METHODS:
            raise ValueError(f"Seed.method must be one of {SEED_METHODS}, got {self.method!r}")
        for name in ("ambiguous", "refused"):
            if not isinstance(getattr(self, name), (bool, np.bool_)):
                raise TypeError(f"Seed.{name} must be a bool")
            object.__setattr__(self, name, bool(getattr(self, name)))


@dataclass(frozen=True, eq=False)
class Guide:
    """The level-1 guide of one image pair, a pure function of its key (ARCH 6.2; W13, N12).

    nodes: the pair's GuideNodes; q (n, 6) f8 scaled affine6 warp per node, NaN where not solved; status (n,) i8:
    the accepted status per node (NOT_REACHED for a node never solved); zncc (n,) f8; parent (n,) i8: the node whose
    transported warp started this node (-1 for seeds and unreached nodes); round (n,) i8: the propagation round that
    solved it (0 for seeds, -1 unreached); seeds: the pair's `Seed`s; key: the 64-hex guide key (`core.guide.guide_key`).
    """

    nodes: GuideNodes
    q: np.ndarray
    status: np.ndarray
    zncc: np.ndarray
    parent: np.ndarray
    round: np.ndarray
    seeds: tuple[Seed, ...]
    key: str

    def __post_init__(self) -> None:
        if not isinstance(self.nodes, GuideNodes):
            raise TypeError("Guide.nodes must be a GuideNodes")
        n = self.nodes.n
        _put(self, "q", np.float64, (n, None))
        _put(self, "status", np.int8, (n,), _INT)
        _put(self, "zncc", np.float64, (n,))
        for name in ("parent", "round"):
            _put(self, name, np.int64, (n,), _INT)
        object.__setattr__(self, "seeds", tuple(self.seeds))
        if not all(isinstance(s, Seed) for s in self.seeds):
            raise TypeError("Guide.seeds must hold Seed values only")
        if not isinstance(self.key, str):
            raise TypeError("Guide.key must be a str")

    def arrays(self) -> dict[str, np.ndarray]:
        """Every array of the guide by name: its nodes, its per-node solution, its seeds (method as the index into
        SEED_METHODS) and its key as ASCII bytes (the content of guide.npz and of the digest)."""
        nodes, seeds = self.nodes, self.seeds
        out = {"node_x": nodes.xs, "node_y": nodes.ys, "node_neighbours": nodes.neighbours,
               "node_material": nodes.material, "node_component": nodes.component, "node_valid": nodes.valid,
               "q": self.q, "status": self.status, "zncc": self.zncc, "parent": self.parent, "round": self.round,
               "seed_q": np.array([s.q for s in seeds], dtype=np.float64).reshape(len(seeds), 6),
               "key": np.frombuffer(self.key.encode("utf-8"), dtype=np.uint8)}
        for name, dtype in (("node", np.int64), ("zncc", np.float64), ("uniqueness", np.float64),
                            ("angle_deg", np.float64), ("component", np.int64), ("ambiguous", np.bool_),
                            ("refused", np.bool_)):
            out["seed_" + name] = np.array([getattr(s, name) for s in seeds], dtype=dtype)
        out["seed_method"] = np.array([SEED_METHODS.index(s.method) for s in seeds], dtype=np.int64)
        return out

    def digest(self) -> str:
        """The S1 `result_digest` of `arrays()` (the guide's canary, N12; stored in provenance and guide.npz). The
        key is part of it: a guide is identified by what it is a function of and by what it holds."""
        return result_digest(self.arrays())


@dataclass(frozen=True, eq=False)
class DenseSolution:
    """The dense points of one image pair (ARCH 6.2 level 2).

    batch: the SolvedBatch at the requested points, in request order; parent (n,) i8: the guide node whose
    transported warp gave the reported solution (-1 when no accepted node of the point's ROI component exists);
    rank (n,) i2: 0 = the nearest accepted node, 1.. the retry ladder, -1 none; flags (n,) u2: `Flag` bits
    (RETRY_USED, GUIDE_FAR).
    """

    batch: SolvedBatch
    parent: np.ndarray
    rank: np.ndarray
    flags: np.ndarray

    def __post_init__(self) -> None:
        if not isinstance(self.batch, SolvedBatch):
            raise TypeError("DenseSolution.batch must be a SolvedBatch")
        n = self.batch.n
        _put(self, "parent", np.int64, (n,), _INT)
        _put(self, "rank", np.int16, (n,), _INT)
        _put(self, "flags", np.uint16, (n,), _INT)


@dataclass(frozen=True)
class FieldProgress:
    """What the public `progress` callable receives: image `frame` (1..n_frames) of `n_frames`, the stage (one of
    STAGES) and `done` of `total` units of that stage (FFT trials, guide rounds, dense blocks, files)."""

    frame: int
    n_frames: int
    stage: str
    done: int
    total: int

    def __post_init__(self) -> None:
        if self.stage not in STAGES:
            raise ValueError(f"stage must be one of {STAGES}, got {self.stage!r}")
        if not 1 <= self.frame <= self.n_frames:
            raise ValueError(f"frame must be 1..n_frames ({self.n_frames}), got {self.frame}")
        if not 0 <= self.done <= self.total:
            raise ValueError(f"done must be 0..total ({self.total}), got {self.done}")
