"""kappa: the predicted sigma calibrated on the same-settings noise floor (KR-222; plan S8 track A, A3).

Provenance: I0 stub written by the S8 I0 agent from plans/S8_S9_TRACKS.md section 2 (interface stubs); bodies
written by the S8 track A builder from the plan (A3, rules 1, 2) and KR-222 (specification level); no third-party
code.

kappa_c = sigma_emp,c / RMS sigma_pred,c per displacement component over the floor's valid points (CONVERGED and not
SATURATED; MASKED and SATURATED points take no part, contract rule (5)); sigma_emp is the floor's pooled sigma
(KR-202, GPG2 Ex. 5.1). Its 95 % CI is a block bootstrap: the floor's points grouped into squares of `block_px` >= S
px (KR:1718; the stationary floor field), blocks drawn with replacement `n_boot` times, the same draws for every
component, seeded by `kdic.seeds.derive(seed_key, ROUTINE)` (plan rule 1; lead ruling 27 (a): K-DIC's own key of
inputs and settings, never the thread count). The sums are numpy reductions in a fixed order (no BLAS), so the CI
bytes repeat. Only a COMPLIANT floor is used (rule 2); an FA-GN run is "not computed" (contract rule (1)).
"""
from __future__ import annotations

import dataclasses
import json
import math
import warnings
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import numpy as np

import kdic._testing as _testing   # by full name, not through kdic.__getattr__ (lead ruling 60 (e))
import kdic.seeds as seeds        # by full name, not through kdic.__getattr__ (lead rulings 60 (e), 91 (f))
from kdic.core import accept as acc
from kdic.core import gradient_cov as gcov
from kdic.metrology import floors
from kdic.metrology.propagate import FAGN_SIGMA_WITHHELD
from kdic.metrology.records import Calibration, ComponentKappa, attach_floor
from kdic.status import Flag, Status

ROUTINE = "kappa_block_bootstrap"
# The PROVISIONAL file as package data of kdic.metrology (pyproject.toml), byte-identical to validation/criteria/
# provisional/s8_kappa_bootstrap.json (a test pins it), as S6 packages k_acc, so that a wheel-installed kdic finds it
# (lead ruling 58 1.28 (d), A-p).
BOOTSTRAP_NAME = "s8_kappa_bootstrap.json"
BOOTSTRAP_PATH = Path(str(resources.files("kdic.metrology").joinpath(BOOTSTRAP_NAME)))
BOOTSTRAP_SCHEMA = "kdic-provisional-kappa-bootstrap/1"
KAPPA_FLAG = 0.3                  # KR-222 (d), KR:1728 [prop]; the value of S8.kr222d_flag (a test pins it)
COMPONENTS = ("u", "v")
CALIBRATED_LABEL = "calibrated on a static (abbreviated) floor: a lower bound on the noise during the test"   # D-81m
FLAG_TEXT = ("FLAG (KR-222 (d)): |kappa - 1| > {limit:g} for {which}; the first suspects are interpolation and "
             "quantisation")
__all__ = ["kappa", "zscores", "kappa_flag", "ZScores", "NotComputed", "FloorNotCompliant", "FAGN_SIGMA_WITHHELD",
           "load_kappa_bootstrap"]


@dataclass(frozen=True)
class KappaBootstrap:
    """The bootstrap constants of the PROVISIONAL file (ruling 51 1.8 (b)): draws and the CI level (KR-222)."""

    n_boot: int
    ci_level: float
    state: str
    label: str
    path: str


def load_kappa_bootstrap(path=None) -> KappaBootstrap:
    """n_boot and ci_level from the PROVISIONAL file (one loader): the package-data copy kdic/metrology/
    s8_kappa_bootstrap.json of validation/criteria/provisional/s8_kappa_bootstrap.json, or `path`."""
    p = Path(path) if path is not None else BOOTSTRAP_PATH
    if not p.is_file():
        raise FileNotFoundError(f"the provisional kappa bootstrap file {p} is absent (plan S5.5a freezes "
                                "defaults_v0.1.json, which replaces s8_kappa_bootstrap.json)")
    doc = json.loads(p.read_text(encoding="utf-8"))
    if doc.get("schema") != BOOTSTRAP_SCHEMA or doc.get("state") != "PROVISIONAL":
        raise ValueError(f"{p} is not a {BOOTSTRAP_SCHEMA} file in state PROVISIONAL")
    n, level = doc.get("n_boot"), doc.get("ci_level")
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(f"{p}: n_boot must be a positive integer, got {n!r}")
    if isinstance(level, bool) or not isinstance(level, (int, float)) or not (math.isfinite(level) and 0 < level < 1):
        raise ValueError(f"{p}: ci_level must lie in (0, 1), got {level!r}")
    return KappaBootstrap(n, float(level), doc["state"], str(doc.get("label", "")), str(p))


class NotComputed(ValueError):
    """kappa is not computed for this run (an FA-GN run, a low-pass filtered run); `reason` is the text."""

    def __init__(self, reason: str):
        super().__init__(f"kappa not computed: {reason}")
        self.reason = reason


class FloorNotCompliant(ValueError):
    """The floor is STEP-RELAXED or NON-COMPLIANT for these settings; kappa needs a COMPLIANT floor (rule 2)."""


@dataclass(frozen=True)
class ZScores:
    """z = (measured - truth_filtered) / sigma_cal (KR-222 (b)); std (ddof 1) and the |z| <= 2 coverage over the
    finite z, and their count."""

    z: np.ndarray
    std: float
    coverage: float
    n: int


def _floor_settings(floor_result):
    from kdic.settings import AnalysisSettings  # noqa: PLC0415
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return AnalysisSettings.from_document(floor_result.blocks["settings"])


def floor_of(floor_result, settings):
    """The NoiseFloor (records) of the floor result under its own effective settings (its floor_id)."""
    return floors.floor_from_result(_floor_settings(floor_result), floor_result).floor


def _same(floor_settings, settings) -> bool:
    if floor_settings.settings_id == settings.settings_id:
        return True
    if not acc.uses_provisional_k_acc(settings):            # the echo differs only by the applied PROVISIONAL k_acc
        return False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return dataclasses.replace(settings, acceptance=floor_settings.acceptance).settings_id == \
            floor_settings.settings_id


def compliance(floor_result, settings) -> str:
    """"COMPLIANT", or raises FloorNotCompliant with the binding's text (STEP-RELAXED, NON-COMPLIANT), or
    records.FloorMismatchError (other settings than the step, KR-202 (d))."""
    fs = _floor_settings(floor_result)
    if _same(fs, settings):
        return "COMPLIANT"
    b = attach_floor(settings, floor_of(floor_result, settings))
    raise FloorNotCompliant(f"kappa needs a COMPLIANT floor (same settings_id, step included; KR:1718); this floor "
                            f"is {b.text}; fix: compute the floor with exactly the run's settings (k-dic noise-floor)")


def valid_points(result) -> np.ndarray:
    """(F, P) bool: CONVERGED and not SATURATED (contract rule (5))."""
    ok = np.asarray(result.status) == Status.CONVERGED
    if result.flags is not None:
        ok &= (np.asarray(result.flags) & int(Flag.SATURATED)) == 0
    return ok


def block_ids(x, y, block_px: float) -> np.ndarray:
    """One integer id per point: the square of side block_px (from the origin) that holds it."""
    ix = np.floor(np.asarray(x, dtype=float) / block_px).astype(np.int64)
    iy = np.floor(np.asarray(y, dtype=float) / block_px).astype(np.int64)
    return ix * (int(iy.max(initial=0)) + 1) + iy


def bootstrap_seed(seed_key: str) -> int:
    return seeds.derive(seed_key, ROUTINE)


def _ratio_draws(values, pred2, inv, counts):
    """kappa of every draw: counts (n_boot, n_blocks) of each block, inv the block of each value."""
    nb = counts.shape[1]
    n = np.bincount(inv, minlength=nb).astype(float)
    s1, s2 = np.bincount(inv, values, nb), np.bincount(inv, values * values, nb)
    sp = np.bincount(inv, pred2, nb)
    big_n, big_s1 = (counts * n).sum(axis=1), (counts * s1).sum(axis=1)
    var = ((counts * s2).sum(axis=1) - big_s1 * big_s1 / big_n) / (big_n - 1)
    return np.sqrt(np.maximum(var, 0.0)) / np.sqrt((counts * sp).sum(axis=1) / big_n)


def kappa(floor_result, settings, *, seed_key, n_boot=None, block_px=None):
    """records.Calibration from a COMPLIANT floor, with the block-bootstrap CI (rule 2).

    floor_result: the `DisplacementResult` of the static series analysed with `settings`; seed_key: K-DIC's own key
    of inputs and settings (e.g. the run's job key); n_boot: draws; block_px: block side in px
    (default and minimum: the subset size S); n_boot and the CI level default to the PROVISIONAL file's
    (`load_kappa_bootstrap`). Raises NotComputed (FA-GN), FloorNotCompliant or FloorMismatchError."""
    if settings.shape_function.solver == "fagn" or \
            floor_result.blocks.get("settings", {}).get("settings", {}).get("shape_function", {}).get("solver") == "fagn":
        raise NotComputed(FAGN_SIGMA_WITHHELD)
    compliance(floor_result, settings)
    size = settings.subset.size
    block = float(size if block_px is None else block_px)
    if block < size:
        raise ValueError(f"block_px must be at least the subset size S = {size} px (KR-222), got {block_px}")
    constants = load_kappa_bootstrap()
    n_boot = constants.n_boot if n_boot is None else int(n_boot)
    ok = valid_points(floor_result)
    ids = np.broadcast_to(block_ids(floor_result.x, floor_result.y, block), ok.shape)[ok]
    blocks, inv = np.unique(ids, return_inverse=True)
    rng = np.random.Generator(np.random.PCG64(bootstrap_seed(seed_key)))
    draws = rng.integers(0, blocks.size, size=(n_boot, blocks.size))
    counts = np.stack([np.bincount(row, minlength=blocks.size) for row in draws]).astype(float)
    tail = (1 - constants.ci_level) / 2
    out = []
    for name in COMPONENTS:
        pred = getattr(floor_result, "sigma_" + name)
        if pred is None:
            raise ValueError(f"the floor result holds no sigma_{name}; kappa needs the predicted sigma (KR-080)")
        values, p = np.asarray(getattr(floor_result, name))[ok], np.asarray(pred)[ok]
        k = floors.pooled_sigma(values[None, :]) / np.sqrt(np.mean(p ** 2))
        lo, hi = np.quantile(_ratio_draws(values, p * p, inv, counts), [tail, 1 - tail])
        if _testing.mutant_is("T14"):              # teeth T14: kappa forced to 1 (the variance halved in uncertainty)
            k = lo = hi = 1.0
        out.append(ComponentKappa(name, float(k), float(min(lo, k)), float(max(hi, k))))
    return Calibration(components=tuple(out), floor_id=floor_of(floor_result, settings).floor_id)


def zscores(measured, truth_filtered, sigma_cal):
    """z-scores on a multi-realisation set (KR-222 (b)): z = (measured - truth_filtered) / sigma_cal."""
    z = (np.asarray(measured, dtype=float) - np.asarray(truth_filtered, dtype=float)) / np.asarray(sigma_cal, float)
    good = z[np.isfinite(z)]
    if good.size < 2:
        raise ValueError("z-scores need at least two finite values")
    return ZScores(z, float(np.std(good, ddof=1)), float(np.mean(np.abs(good) <= 2)), int(good.size))


def kappa_flag(calibration) -> str | None:
    """KR-222 (d)'s FLAG text when |kappa - 1| > KAPPA_FLAG for a component, else None."""
    bad = [f"{c.component} (kappa {c.kappa:.4g})" for c in calibration.components if abs(c.kappa - 1) > KAPPA_FLAG]
    return FLAG_TEXT.format(limit=KAPPA_FLAG, which=", ".join(bad)) if bad else None


def labels(result) -> list[str]:
    """D-81m's calibrated label, and ruling 10's upper bound for a chained reference."""
    out = [CALIBRATED_LABEL]
    if result.blocks.get("reference", {}).get("mode") in gcov.CHAINED:
        out.append(gcov.UPPER_BOUND)
    return out
