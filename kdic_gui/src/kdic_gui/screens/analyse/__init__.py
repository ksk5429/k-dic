# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""Analyse tab (spec 002): image series, ROI, scale, settings with the advisor, run, fields and strain, export,
report, the training project. Replaces the placeholder `screens/analyse.py` (contracts/gui_shell_and_worker.md §1).

Qt and the engine load inside `create`, never at discovery.
"""
from __future__ import annotations

TITLE = "Analyse"
ORDER = 20


def create(context):
    from kdic_gui.screens.analyse.views.workspace import AnalyseScreen  # noqa: PLC0415
    return AnalyseScreen(context)
