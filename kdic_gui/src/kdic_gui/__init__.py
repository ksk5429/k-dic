"""K-DIC desktop application: the kdic-gui.exe shell around the K-DIC engine (distribution pykdic-gui).

Copyright (c) 2026 Kyeong-Sun Kim. BSD-3-Clause. The engine (`kdic`, distribution pykdic) never imports this
package. Qt and PySide6 are used under the GNU LGPL v3 (see kdic_gui.about.qt_notice).
"""
from __future__ import annotations

# The one version source (pyproject reads it by attr): 0.1.0.devN, N the lead's (D-59d), or the S10 candidate's 0.1.0
# (kdic.release.is_lab_version; lead ruling 78 (c)).
__version__ = "0.1.0.dev1"

APP_NAME = "K-DIC"
# RELEASE_NAME, the name users see (D-65b; spec 002 FR-002), and LABEL, the label every Lab Release 1.0 build shows
# (D-63a; spec 001 FR-002), are kdic.release's (lead ruling 78 (c)): read when first used, so that importing this
# package (--version, --verify-install, the Qt-free models) still loads no engine.
_FROM_KDIC_RELEASE = ("LABEL", "RELEASE_NAME")


def __getattr__(name: str):
    if name in _FROM_KDIC_RELEASE:
        import kdic.release  # noqa: PLC0415
        return getattr(kdic.release, name)
    raise AttributeError(f"module 'kdic_gui' has no attribute {name!r}")


def display_name() -> str:
    """The build as users see it: kdic.release's RELEASE_NAME with this version beside it, "<name> (0.1.0.devN)"."""
    import kdic.release  # noqa: PLC0415
    return f"{kdic.release.RELEASE_NAME} ({__version__})"
