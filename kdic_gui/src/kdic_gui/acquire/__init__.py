# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""Acquire screens of kdic-gui.exe (lane GUI builder A): spec 001's journey as the Acquire tab.

`create(context)` follows the shell's screen protocol; `register_acquire_tab(window)` is what the shell calls after
its tabs exist: it replaces the "Acquire" tab's widget in place (or inserts the tab first) and returns the screen.
Qt is imported inside the functions, so importing this package stays Qt-free. The package never imports the engine
(`kdic`, rule B11) and reaches the acquisition core only through `kdic_gui.acquire.port`.
"""
from __future__ import annotations

TITLE = "Acquire"
ORDER = 10


def create(context, backend=None, analyse_roi=None):
    from kdic_gui.acquire.backend import resolve_backend  # noqa: PLC0415
    from kdic_gui.acquire.screen import AcquireScreen  # noqa: PLC0415
    return AcquireScreen(context, resolve_backend(backend), analyse_roi=analyse_roi)


def analyse_roi_of(window):
    """A callable giving the region of interest of `window`'s Analyse tab (its session's roi), or None while the
    window has no Analyse tab or no region is drawn (ACQ-GUI a: the exposure check's region)."""
    from PySide6.QtWidgets import QWidget  # noqa: PLC0415

    from kdic_gui.acquire.region import ANALYSE_SCREEN  # noqa: PLC0415

    def read():
        screen = window.findChild(QWidget, ANALYSE_SCREEN)
        return getattr(getattr(screen, "session", None), "roi", None)
    return read


def register_acquire_tab(window, backend=None):
    """Put the Acquire screen into `window`'s tab widget named "screens"; returns the new screen."""
    import sys  # noqa: PLC0415

    from PySide6.QtWidgets import QTabWidget  # noqa: PLC0415

    from kdic_gui import LABEL, __version__  # noqa: PLC0415
    from kdic_gui.shell import ShellContext  # noqa: PLC0415
    tabs = window.findChild(QTabWidget, "screens")
    if tabs is None:
        raise RuntimeError("the window has no tab widget named 'screens'")
    context = ShellContext(version=__version__, label=LABEL, frozen=bool(getattr(sys, "frozen", False)))
    screen = create(context, backend, analyse_roi_of(window))
    titles = [tabs.tabText(i) for i in range(tabs.count())]
    if TITLE in titles:
        index = titles.index(TITLE)
        old = tabs.widget(index)
        current = tabs.currentIndex()
        tabs.removeTab(index)
        tabs.insertTab(index, screen, TITLE)
        tabs.setCurrentIndex(current)
        if hasattr(old, "shutdown"):
            old.shutdown()
        old.deleteLater()
    else:
        tabs.insertTab(0, screen, TITLE)
    return screen
