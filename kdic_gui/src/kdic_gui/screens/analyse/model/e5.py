# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""Demo E5 as a labelled demonstration (T082; FR-030; D-47a, D-48a): a project of kind `e5_demonstration` passes
"demonstration, no acceptance claim" to every run and report (through `analyse(..., labels=)`), shows it on every
Analyse step, and never offers a comparison with a "true" motion (the lab has no stage to give one). The training
check stays off for every project that is not the training project."""
from __future__ import annotations

DEMO_LABEL = "demonstration, no acceptance claim"
KIND = "e5_demonstration"


def project_kind(e5: bool) -> str:
    return KIND if e5 else "ordinary"


def project_name(input_name: str, e5: bool) -> str:
    return f"{input_name}_E5.kdicproj" if e5 else f"{input_name}.kdicproj"


def labels_for(kind: str) -> tuple[str, ...]:
    return (DEMO_LABEL,) if kind == KIND else ()
