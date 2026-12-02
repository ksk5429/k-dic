# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""Help tab (spec 002 FR-031): the manual, the quick starts in English and Korean, the tutorials and the export
dictionary, offline. Replaces the placeholder `screens/help.py`; Help > About stays the shell's menu."""
from __future__ import annotations

TITLE = "Help"
ORDER = 90


def create(context):
    from kdic_gui.screens.help.browser import HelpBrowser  # noqa: PLC0415
    return HelpBrowser(context)
