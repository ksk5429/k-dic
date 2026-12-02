# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""The advisor panel's model (data-model §5; FR-017; KR-083) over `kdic.advise` and `kdic.advisor_noise`.

The table, the suggestion ("the smallest subset that meets the member's target"), the labels and the rule-of-thumb
flags are the engine's. A size's own flags come from asking the advisor about that size alone; every size stays
selectable (flagged, never refused). The noise comes from two static images (`advisor_noise`) or is typed.
"""
from __future__ import annotations

from dataclasses import dataclass

from kdic_gui.screens.analyse.backend import EngineUnavailable
from kdic_gui.screens.analyse.model import refusals as R

LABEL = "predicted; random part only; bias not included"


class AdvisorRefused(Exception):
    def __init__(self, refusals) -> None:
        self.refusals = list(refusals)
        super().__init__(R.render(self.refusals))


@dataclass(frozen=True)
class AdviceTable:
    rows: tuple
    recommended: int | None
    recommendation: str
    labels: tuple[str, ...]
    tradeoff: str
    flags: dict
    selectable: tuple[int, ...]


def _strain_spec(engine, strain, step):
    if strain is None or strain[0] in (None, "none"):
        return None
    method, half_width = strain
    if method == "WG":
        return engine.StrainSpec("WG")
    if method == "CD":
        return engine.StrainSpec("CD", step=step)
    return engine.StrainSpec(method, step=step, half_width=half_width)


def advise_table(engine, *, sizes, sigma_d: float, shape: str = "affine6", target_noise: float | None = None,
                 target_l10: float | None = None, step: int | None = None, strain=None,
                 feature_size_px: float | None = None) -> AdviceTable:
    sizes = tuple(int(s) for s in sizes)
    if not sizes:
        raise AdvisorRefused([R.own("the advisor needs candidate subset sizes", "no size was given.",
                                    "Enter sizes such as 15, 21, 31, 41.", "Press Advise again.", "sizes")])
    try:
        spec = _strain_spec(engine, strain, step)
        common = dict(target_noise=target_noise, target_l10=target_l10, step=step, strain=spec,
                      feature_size_px=feature_size_px)
        advice = engine.advise(",".join(map(str, sizes)), shape, sigma_d, **common)
        flags = {s: tuple(engine.advise(str(s), shape, sigma_d, step=step, strain=spec,
                                        feature_size_px=feature_size_px).warnings) for s in sizes}
    except EngineUnavailable as exc:
        raise AdvisorRefused([R.unavailable(exc)]) from None
    except (ValueError, TypeError) as exc:
        raise AdvisorRefused(R.from_exception(exc)) from None
    return AdviceTable(tuple(advice.rows), advice.recommended, advice.recommendation, tuple(advice.labels),
                       advice.tradeoff, flags, sizes)


def noise_from_statics(engine, static_a, static_b):
    """The noise estimate from two static images of the same set-up (contract §2, STUB `advisor_noise`)."""
    try:
        return engine.advisor_noise(str(static_a), str(static_b))
    except EngineUnavailable as exc:
        raise AdvisorRefused([R.unavailable(exc)]) from None
    except (ValueError, OSError) as exc:
        raise AdvisorRefused(R.from_exception(exc)) from None
