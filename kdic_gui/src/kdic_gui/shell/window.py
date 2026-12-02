"""The kdic-gui.exe main window: a label banner, one tab per discovered screen, Help > About and Help > Copy instructions
for your AI assistant (D-85d), a status line.

The Lab Release label appears in the title, the banner and the status bar (D-63a: "label everywhere").
"""
from __future__ import annotations

import sys

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QGuiApplication
from PySide6.QtWidgets import (
    QDialog, QDialogButtonBox, QLabel, QMainWindow, QMessageBox, QPlainTextEdit, QTabWidget, QVBoxLayout, QWidget,
)

from kdic_gui import APP_NAME, LABEL, __version__, display_name
from kdic_gui.shell import ShellContext
from kdic_gui.shell.tabs import add_screens, check_screens_before_close, register_acquire, shutdown_screens


class AboutDialog(QDialog):
    def __init__(self, parent: QWidget | None = None) -> None:
        from kdic_gui.about import about_text  # noqa: PLC0415
        super().__init__(parent)
        self.setWindowTitle(f"About {APP_NAME}")
        self.setObjectName("about_dialog")
        self._text = about_text()
        layout = QVBoxLayout(self)
        view = QPlainTextEdit(self._text)
        view.setReadOnly(True)
        view.setObjectName("about_text")
        view.setMinimumSize(640, 360)
        layout.addWidget(view)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def text(self) -> str:
        return self._text


STARTING_TEXT = ("Starting K-DIC: the analysis engine is loading (a few seconds, longer on a busy PC). The screens "
                 "appear here when it has loaded.")


class MainWindow(QMainWindow):
    def __init__(self, *, deferred: bool = False) -> None:
        """`deferred`: the window opens with a "Starting" tab and builds its screens when `start_screens()` is called
        (`kdic_gui.cli.run_window` calls it once the engine has loaded off the window's thread; lead ruling 96 (c))."""
        super().__init__()
        self.setObjectName("kdic_main_window")
        self.setWindowTitle(f"{display_name()} — {LABEL}")
        self.resize(1100, 720)
        context = ShellContext(version=__version__, label=LABEL, frozen=bool(getattr(sys, "frozen", False)))
        central = QWidget(self)
        layout = QVBoxLayout(central)
        self._banner = QLabel(f"{display_name()}  |  {LABEL}")
        self._banner.setObjectName("label_banner")
        self._banner.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._banner.setWordWrap(True)  # the longer build name still fits 1366 x 768 at 150 % (SC-010)
        self._banner.setStyleSheet("background:#fff3cd; color:#664d03; padding:4px; font-weight:bold;")
        layout.addWidget(self._banner)
        self._tabs = QTabWidget(central)
        self._tabs.setObjectName("screens")
        self._context, self._starting = context, None
        layout.addWidget(self._tabs)
        self.acquire_registration = None
        if deferred:
            self._starting = QLabel(STARTING_TEXT)
            self._starting.setObjectName("starting_text")
            self._starting.setWordWrap(True)
            self._starting.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self._tabs.addTab(self._starting, "Starting")
        else:
            self.start_screens()
        self._closed = False
        self.setCentralWidget(central)
        self._status = QLabel(LABEL)
        self.statusBar().addPermanentWidget(self._status)
        help_menu = self.menuBar().addMenu("&Help")
        about = QAction(f"&About {APP_NAME}", self)
        about.triggered.connect(lambda: self.open_about().exec())
        help_menu.addAction(about)
        brief = QAction("Copy instructions for your AI assistant", self)
        brief.triggered.connect(lambda: self.copy_ai_brief().exec())
        help_menu.addAction(brief)

    def start_screens(self) -> None:
        """One tab per discovered screen, then Acquire's registration (once; the "Starting" tab goes)."""
        if self.acquire_registration is not None:
            return
        if self._starting is not None:
            self._tabs.removeTab(self._tabs.indexOf(self._starting))
            self._starting.deleteLater()
            self._starting = None
        add_screens(self._tabs, self._context)
        self.acquire_registration = register_acquire(self, self._tabs, self._context)

    def screens_started(self) -> bool:
        return self.acquire_registration is not None

    def copy_ai_brief(self) -> QMessageBox:
        """Help > Copy instructions for your AI assistant (D-85d): the bundled brief onto the clipboard, and a box
        that says so; a brief not in this build is said, and the clipboard is left as it was."""
        from kdic_gui.screens.help import ai_brief  # noqa: PLC0415
        text, said = ai_brief.read_brief()
        if text is not None:
            QGuiApplication.clipboard().setText(text)
        box = QMessageBox(QMessageBox.Icon.Information if text is not None else QMessageBox.Icon.Warning,
                          "Instructions for your AI assistant", said, QMessageBox.StandardButton.Close, self)
        box.setObjectName("ai_brief_box")
        return box

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt's name
        """Each screen checks first (Analyse: values not saved); then cancel running engine jobs and wait at most
        2 s per screen; a job that does not stop leaves its run folder incomplete, never complete (contract §3,
        FR-019)."""
        if not self._closed:
            self._closed = True
            check_screens_before_close(self._tabs)
            late = shutdown_screens(self._tabs, 2.0)
            if late:
                print(f"k-dic: still stopping when the window closed: {', '.join(late)}", file=sys.stderr)
        super().closeEvent(event)

    def tab_titles(self) -> list[str]:
        return [self._tabs.tabText(i) for i in range(self._tabs.count())]

    def tab_text(self, index: int) -> str:
        """All label text of tab `index` (tests and the smoke read placeholders through it)."""
        return "\n".join(w.text() for w in self._tabs.widget(index).findChildren(QLabel))

    def banner_text(self) -> str:
        return self._banner.text()

    def status_text(self) -> str:
        return self._status.text()

    def open_about(self) -> AboutDialog:
        dialog = AboutDialog(self)
        dialog.setModal(True)
        return dialog
