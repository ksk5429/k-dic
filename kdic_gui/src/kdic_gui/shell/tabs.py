# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""The window's tabs: every discovered screen (kdic_gui.screens), then builder A's Acquire registration, and the
shutdown of screens that own a worker when the window closes (contracts/gui_shell_and_worker.md §1, §3).

A screen that fails to start, or an Acquire registration that fails, becomes a tab that says so in words; the
window still opens (the other screens stay usable). `kdic_gui.acquire.register_acquire_tab(window)` replaces the
Acquire placeholder in place (GUI log, builder A, A.0); while that name is absent the placeholder stays.
"""
from __future__ import annotations

import importlib
import traceback

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QTabWidget, QVBoxLayout, QWidget

from kdic_gui.shell.registry import discover

ACQUIRE_MODULE = "kdic_gui.acquire"


def error_widget(title: str, exc: BaseException, label: str) -> QWidget:
    w = QWidget()
    w.setObjectName(f"screen_error_{title.lower()}")
    layout = QVBoxLayout(w)
    text = QLabel(f"The {title} screen could not start: {type(exc).__name__}: {exc}\n\n"
                  "The other screens still work. Report this message to the lead with the version shown above.\n\n"
                  f"{label}")
    text.setWordWrap(True)
    text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    layout.addWidget(text)
    layout.addStretch(1)
    return w


def add_screens(tabs: QTabWidget, context) -> None:
    for screen in discover():
        try:
            widget = screen.create(context)
        except Exception as exc:  # noqa: BLE001 - one broken screen must not stop the window
            traceback.print_exc()
            widget = error_widget(screen.TITLE, exc, context.label)
        tabs.addTab(widget, screen.TITLE)


def register_acquire(window, tabs: QTabWidget, context) -> str:
    """Call builder A's `register_acquire_tab(window)`; returns what happened, in words."""
    try:
        module = importlib.import_module(ACQUIRE_MODULE)
    except ImportError:
        return "Acquire: placeholder (kdic_gui.acquire is not in this build)"
    register = getattr(module, "register_acquire_tab", None)
    if register is None:
        return "Acquire: placeholder (register_acquire_tab is not in this build yet)"
    try:
        register(window)
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        index = next((i for i in range(tabs.count()) if tabs.tabText(i) == "Acquire"), None)
        if index is None:
            index = 0
        else:
            tabs.removeTab(index)
        tabs.insertTab(index, error_widget("Acquire", exc, context.label), "Acquire")
        return f"Acquire: failed ({exc})"
    return "Acquire: registered"


def check_screens_before_close(tabs: QTabWidget) -> None:
    """Each tab widget with `close_check()` checks before the window closes (Analyse: values not saved, GUI-UX
    lead ruling 41 (c)); one that fails does not stop the others or the closing."""
    for i in range(tabs.count()):
        check = getattr(tabs.widget(i), "close_check", None)
        if callable(check):
            try:
                check()
            except Exception:  # noqa: BLE001 - closing must go on
                traceback.print_exc()


def shutdown_screens(tabs: QTabWidget, timeout_s: float = 2.0) -> list[str]:
    """Shut down every tab widget that has `shutdown()`; returns the titles that did not stop in time."""
    late = []
    for i in range(tabs.count()):
        stop = getattr(tabs.widget(i), "shutdown", None)
        if callable(stop):
            try:
                if stop() is False:
                    late.append(tabs.tabText(i))
            except Exception:  # noqa: BLE001 - closing must go on for the other screens
                traceback.print_exc()
                late.append(tabs.tabText(i))
    return late
