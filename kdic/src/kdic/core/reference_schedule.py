"""The reference schedule of a run: which image each frame is correlated against (plan S7b rules 4 and 5; KR-050,
KR-052), and the automatic update's trigger with its PROVISIONAL k_upd (track K).

Provenance: written by the S7b I0 agent (the refusal version) and replaced by the S7b track R2 builder from
plans/S7B_TRACKS.md sections 1-3 (rules 1, 4 and 5, Track R2) and KDIC_REQUIREMENTS.md KR-050 to KR-052
(specification level); no third-party code. Owner: track R2. A signature change is the lead's.

Indices. A schedule's image indices count the run's reference as 0: images[0], or with `Reference.average_n` = N > 1
the average of images[0:N] (rule 5); index j >= 1 is the deformed image images[N - 1 + j]. Rule 4: single (k, 0);
incremental (k, k - 1); periodic `every = n`: r(k) = n floor((k - 1)/n) (each block of n frames against the frame
before it, GPG2 §5.2.1's partitioned correlation, read in plans/logs/S7B_R2.md); leapfrog `step = f`: r(k) = k - f
while k > f, else 0, chained to frame 0; automatic: every frame starts on the current reference (frame 0 first), and
the frame loop moves it to k - 1 when the trigger fires (the pairs here are the plan before any firing, `dynamic`
True). `keep`: the indices a later frame may reference, whose image and track the loop keeps.

The trigger (rule 4; KR-050 `:593`) reads the accepted guide nodes only (rule 1, so that a line cut and a lattice
update the reference at the same frames): `guide_stats` re-solves them at their converged warps for their
`znssd_ratio` (the guide keeps only ZNCC and status). It fires when the median ratio exceeds k_upd, or the accepted
fraction falls below min_fraction x the previous frame's; with no noise estimate for the pair it fires when the median
ZNCC of the guide nodes whose solver exit is converged, read before acceptance (accepted, or rejected by S6's fixed
ZNCC >= 0.9), is below the fallback 0.75, and the fraction clause stays in force; recorded as "fallback trigger: no
noise estimate" (lead ruling 51 1.2 (c): the accepted nodes' median never falls below 0.75 under that acceptance).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from kdic.core import default_state, reference
from kdic.settings import AutoUpdate
from kdic.status import Status

if TYPE_CHECKING:
    from kdic.settings import AnalysisSettings, Reference

RULE = "reference image (GPG row A3)"
# package data (core/provisional/, as s7b_mask_margin.json), byte-identical to CRITERIA_FILE (a test pins it), so
# that an installed or frozen kdic finds it without a repository (lead ruling 190 (c)(1)); its basis names CRITERIA_FILE
K_UPD_PATH = _PACKAGED = Path(__file__).resolve().parent / "provisional" / "s7b_k_upd.json"
CRITERIA_FILE = "validation/criteria/provisional/s7b_k_upd.json"
K_UPD_SCHEMA = "kdic-provisional-k-upd/1"
FALLBACK_NOTE = "fallback trigger: no noise estimate"


@dataclass(frozen=True)
class FrameSchedule:
    """pairs: (current, reference) image indices per frame, in frame order (module docstring: index 0 is the run's
    reference); dynamic: True when a trigger may move the reference during the run (the automatic update); keep: the
    image indices that a later frame may reference, whose image and track the loop keeps."""

    pairs: tuple[tuple[int, int], ...]
    dynamic: bool = False
    keep: frozenset[int] = frozenset()


def refusal(ref: Reference) -> str | None:
    """The sentence refusing a reference this build does not run, or None. Every reference of KR-050 and KR-052 is
    built (S7b-2, track R2), so this is None for every `Reference` (`single(frame != 0)` is `core.reference`'s
    refusal, D-64e)."""
    del ref
    return None


def pairs_for(ref: Reference, n_images: int) -> tuple[tuple[int, int], ...]:
    """The (current, reference) pairs of `ref` over a run of `n_images` input images (module docstring). Raises
    ValueError when fewer than two images remain once N static frames are averaged into one reference."""
    n = int(n_images) - (ref.average_n - 1)
    if n < 2:
        avg = f" ({ref.average_n} averaged into the reference)" if ref.average_n > 1 else ""
        raise ValueError(f"a run needs at least two images (the reference and one deformed image), got "
                         f"{n_images!r}{avg}")
    frames = range(1, n)
    if ref.mode == "incremental":
        return tuple((k, k - 1) for k in frames)
    if ref.mode == "leapfrog":
        return tuple((k, k - ref.step if k > ref.step else 0) for k in frames)
    if ref.mode == "partitioned" and ref.every is not None:
        return tuple((k, ref.every * ((k - 1) // ref.every)) for k in frames)
    return tuple((k, 0) for k in frames)                  # single, and the automatic update before any firing


def schedule(settings: AnalysisSettings, n_images: int) -> FrameSchedule:
    """The schedule of a run of `n_images` input images (rules 4 and 5). Raises ValueError for fewer than two
    images (after averaging) and for every reference `core.reference.pair_plan` refuses."""
    ref = settings.reference
    reference.pair_plan(n_images, ref)                    # its checks: two images, single(frame != 0) (D-64e)
    pairs = pairs_for(ref, n_images)
    if ref.mode == "partitioned" and ref.auto is not None:
        return FrameSchedule(pairs, dynamic=True, keep=frozenset(range(len(pairs))))
    return FrameSchedule(pairs, dynamic=False, keep=frozenset(r for _, r in pairs))


# ------------------------------------------------------------------ the automatic update's k_upd (track K)
@dataclass(frozen=True)
class ProvisionalKUpd:
    """The PROVISIONAL k_upd file (kdic-provisional-k-upd/1): KR-050's [prop] values with their theory check."""

    value: float
    min_fraction: float
    zncc_fallback: float
    state: str
    label: str
    m_min: int
    path: str


def _positive(p: Path, name: str, value, high: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not (math.isfinite(value) and value > 0) or (
            high is not None and value > high):
        raise ValueError(f"{p}: {name} must be a number > 0{'' if high is None else f' and <= {high}'}, got {value!r}")
    return float(value)


def load_provisional_k_upd(path=None) -> ProvisionalKUpd:
    """The PROVISIONAL k_upd file (`K_UPD_PATH` unless `path`), read as `core.accept` reads S6's k_acc file."""
    p = Path(path) if path is not None else K_UPD_PATH
    if not p.is_file():
        raise FileNotFoundError(f"the provisional k_upd file {p} is absent; give Reference.partitioned(auto="
                                "AutoUpdate(k_upd, min_fraction)) explicitly (the file ships inside the K-DIC "
                                "package: reinstall K-DIC to restore it)")
    doc = json.loads(p.read_text(encoding="utf-8"))
    default_state.check(doc, p, K_UPD_SCHEMA)              # PROVISIONAL, or FROZEN with its frozen_as block
    return ProvisionalKUpd(_positive(p, "value", doc.get("value")),
                           _positive(p, "min_fraction", doc.get("min_fraction"), high=1.0),
                           _positive(p, "fallback.tau", (doc.get("fallback") or {}).get("tau"), high=1.0),
                           doc["state"], str(doc.get("label", "")), int(doc["derivation"]["m_min"]), str(p))


@dataclass(frozen=True)
class AutoTrigger:
    """The automatic update's trigger as applied (rule 4; KR-050 `:593`): k_upd and min_fraction (the k_upd file's
    state, "PROVISIONAL" or "FROZEN", when `Reference.auto` holds AutoUpdate's field defaults, else "settings"), the
    no-noise ZNCC fallback, and the basis text the result's reference block prints (ruling 13)."""

    k_upd: float
    min_fraction: float
    zncc_fallback: float
    state: str
    basis: str = ""
    m_min: int = 0

    def to_dict(self) -> dict:
        """The result's reference.k_upd block: {value, min_fraction, state, basis} (lead ruling 46 (a))."""
        return {"value": self.k_upd, "min_fraction": self.min_fraction, "state": self.state, "basis": self.basis}


def auto_trigger(settings: AnalysisSettings) -> AutoTrigger | None:
    """The applied trigger of a partitioned reference with automatic update, None for every other reference."""
    auto = settings.reference.auto
    if settings.reference.mode != "partitioned" or auto is None:
        return None
    pk = load_provisional_k_upd()
    where = (default_state.FROZEN_RECORD if pk.state == default_state.FROZEN      # a frozen file: its record, always
             else CRITERIA_FILE if Path(pk.path) == _PACKAGED else pk.path)
    if auto == AutoUpdate():
        return AutoTrigger(pk.value, pk.min_fraction, pk.zncc_fallback, pk.state, f"{where} ({pk.label})", pk.m_min)
    return AutoTrigger(auto.k_upd, auto.min_fraction, pk.zncc_fallback, "settings",
                       f"settings (Reference.auto); the no-noise ZNCC fallback from {where}", pk.m_min)


@dataclass(frozen=True)
class DefaultUpdateRule:
    """K-DIC's default rule of the automatic reference update, a read-only description (unit FRZ-KACC-V; public as
    `kdic.default_update_rule()`, beside `kdic.AutoUpdate`): the numbers `auto_trigger` applies when `Reference.auto`
    holds AutoUpdate's field defaults, each one the package file's, with the file's state and its label."""

    k_upd: float
    min_fraction: float
    zncc_fallback: float
    state: str
    source: str

    def to_dict(self) -> dict:
        return {"k_upd": self.k_upd, "min_fraction": self.min_fraction, "zncc_fallback": self.zncc_fallback,
                "state": self.state, "source": self.source}


def default_update_rule() -> DefaultUpdateRule:
    """K-DIC's default update rule, from the package file `load_provisional_k_upd` reads and from nothing else."""
    pk = load_provisional_k_upd()
    return DefaultUpdateRule(pk.value, pk.min_fraction, pk.zncc_fallback, pk.state,
                             f"kdic/core/provisional/{_PACKAGED.name} ({pk.label})")


def k_upd_block(settings: AnalysisSettings) -> dict:
    """The result's reference.k_upd, always the object {value, min_fraction, state, basis} (lead ruling 51 1.1 (c)):
    the applied trigger's with the automatic update, else null numbers and the state saying why."""
    trig = auto_trigger(settings)
    if trig is not None:
        return trig.to_dict()
    ref = settings.reference
    mode = f"partitioned (periodic, every {ref.every})" if ref.mode == "partitioned" else ref.mode
    return {"value": None, "min_fraction": None, "state": f"not applied: reference mode {mode}",
            "basis": "KR-050 (plan S7b rule 4): k_upd applies only to the automatic update, "
                     "Reference.partitioned(auto=AutoUpdate(...))"}


@dataclass(frozen=True)
class GuideStats:
    """The trigger's statistics of one pair's guide (rule 1: guide nodes only): accepted and valid node counts, the
    median `znssd_ratio` of the accepted nodes, the median ZNCC of the nodes whose solver exit is converged, before
    acceptance (CONVERGED or REJECTED_NOISE; lead ruling 51 1.2 (c)) (NaN without one), and whether the pair has a
    noise estimate."""

    accepted: int
    valid: int
    median_ratio: float
    median_zncc: float
    noise_available: bool

    @property
    def fraction(self) -> float:
        return self.accepted / self.valid if self.valid else 0.0

    def to_dict(self) -> dict:
        return {"accepted": self.accepted, "valid": self.valid, "fraction": self.fraction,
                "median_ratio": None if math.isnan(self.median_ratio) else self.median_ratio,
                "median_zncc": None if math.isnan(self.median_zncc) else self.median_zncc,
                "noise_available": self.noise_available}


def _median(a) -> float:
    a = np.asarray(a, dtype=np.float64)
    a = a[np.isfinite(a)]
    return float(np.median(a)) if a.size else math.nan


def guide_stats(solver, g) -> GuideStats:
    """`GuideStats` of the guide `g` of `solver`'s pair: its accepted nodes are re-solved at their converged warps
    (`solver.solve(..., guide=True)`) for their `znssd_ratio`, which the guide does not keep."""
    status = np.asarray(g.status)
    ok = status == Status.CONVERGED
    converged = ok | (status == Status.REJECTED_NOISE)        # solver exit converged, before acceptance
    valid = int(np.count_nonzero(g.nodes.valid))
    noise = solver.noise_doc.get("available", True) is not False
    zncc = _median(np.asarray(g.zncc)[converged])
    if not ok.any():
        return GuideStats(0, valid, math.nan, zncc, noise)
    xs, ys = g.nodes.xs[ok].astype(np.float64), g.nodes.ys[ok].astype(np.float64)
    b = solver.solve(xs, ys, np.asarray(g.q)[ok], guide=True)
    return GuideStats(int(np.count_nonzero(ok)), valid, _median(b.znssd_ratio) if noise else math.nan, zncc, noise)


def fired(trigger: AutoTrigger, stats: GuideStats, previous: GuideStats | None) -> str | None:
    """Which test of the trigger fires on `stats` ("ratio", "fraction" or "fallback"), or None (rule 4). Without a
    noise estimate the ZNCC fallback replaces the ratio test and the fraction test stays (lead ruling 51 1.2 (c))."""
    if not stats.noise_available:
        if not stats.median_zncc >= trigger.zncc_fallback:
            return "fallback"                                   # NaN (no converged node) fires as well
    elif not stats.median_ratio <= trigger.k_upd:
        return "ratio"                                          # NaN (no accepted node) fires as well
    if previous is not None and stats.fraction < trigger.min_fraction * previous.fraction:
        return "fraction"
    return None
