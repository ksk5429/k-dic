# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""The brief K-DIC ships for the member's own AI assistant (D-85a, D-85d): `K-DIC_Instructions_for_AI_EN.md`, which
Help > "Copy instructions for your AI assistant" puts on the clipboard. Qt-free.

It is found as the Help pages are (`browser.docs_root`): the package data `kdic_gui/docs/ai_brief/`, where the build
puts it (a frozen build looks only there), else, in a source checkout, the repository's `docs/ai_brief/`. A brief
that is absent, empty or unreadable is said plainly, and nothing is copied.
"""
from __future__ import annotations

import sys
from pathlib import Path

NAME = "K-DIC_Instructions_for_AI_EN.md"
NOTHING = "Nothing was copied to the clipboard."


def candidates(package: Path | None = None, *, frozen: bool | None = None) -> list[Path]:
    """Where the brief may be, in order (`package`: the kdic_gui package folder)."""
    package = Path(package) if package is not None else Path(__file__).resolve().parents[2]
    frozen = bool(getattr(sys, "frozen", False)) if frozen is None else frozen
    places = [package / "docs" / "ai_brief" / NAME]
    if not frozen:
        places.append(package.parents[2] / "docs" / "ai_brief" / NAME)      # <repo>/kdic_gui/src/kdic_gui
    return places


def read_brief(package: Path | None = None, *, frozen: bool | None = None) -> tuple[str | None, str]:
    """(the brief's text, or None when there is nothing to copy; what to say)."""
    places = candidates(package, frozen=frozen)
    path = next((p for p in places if p.is_file()), None)
    if path is None:
        return None, f"{NAME} is not in this build (looked in {', '.join(str(p) for p in places)}). {NOTHING}"
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return None, f"{NAME} could not be read ({path}: {exc}). {NOTHING}"
    if not text.strip():
        return None, f"{NAME} is empty in this build ({path}). {NOTHING}"
    return text, (f"Copied {NAME} ({len(text):,} characters, from {path}) to the clipboard. Paste it into your AI "
                  "assistant's chat before you ask it about K-DIC.")
