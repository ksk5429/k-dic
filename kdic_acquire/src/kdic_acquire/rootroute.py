"""Which route sets and shows this PC's lab records folder (D-105b), for every text that names it.

Where this install has the ``kdic-acquire`` console command (every pip or source install of kdic_acquire, the kit's
venv among them), the texts name ``kdic-acquire root set`` and ``root show``. The frozen bundle ships k-dic.exe and
kdic-gui.exe only, so there the texts name the window's route instead: the Lab records folder line and its Set lab
records folder button on the Acquire tab, which call the same code (``cli_root.show_lines`` and ``cli_root.root_set``).
Imports nothing of the package, so the refusal catalogue and the record writer can use it."""
from __future__ import annotations

import re
import sys
from pathlib import Path

WINDOW_SET = "the Acquire tab's Set lab records folder button"
WINDOW_SHOW = "the Acquire tab's Lab records folder line"
# Whole phrases first, so that each sentence still reads as one; then any remaining command name.
_PHRASES = (
    ("Run `kdic-acquire root set` once from an administrator PowerShell, or ask the PC's administrator to run it",
     (f"Start K-DIC once as administrator (right-click it, Run as administrator) and set the folder with {WINDOW_SET}, "
      "or ask the PC's administrator to do it")),
    ("Give `kdic-acquire root set` the full path of", f"With {WINDOW_SET}, choose"),
    ("Run `kdic-acquire root set` again with that folder", f"Press {WINDOW_SET} again and choose that folder"),
    ("Run `kdic-acquire root show`;", f"Read {WINDOW_SHOW};"),
    (". `kdic-acquire root show` prints", ". The Acquire tab's Lab records folder line shows"),
    ("`kdic-acquire root show` prints", f"{WINDOW_SHOW} shows"),
    ("(written by kdic-acquire root set)", "(written by root set)"),
    ("set it with: kdic-acquire root set <absolute folder>", f"set it with {WINDOW_SET}"),
)
_SET = re.compile(r"`kdic-acquire root set(?: <[^>`]+>)?`")
_SHOW = re.compile(r"`kdic-acquire root show`")


def console_command() -> bool:
    """True when this install has the kdic-acquire console command: always outside a frozen bundle (the command is
    kdic_acquire's console script); in a frozen bundle only when a kdic-acquire.exe lies beside its program."""
    if not getattr(sys, "frozen", False):
        return True
    return Path(sys.executable).with_name("kdic-acquire.exe").is_file()


def for_this_install(text: str) -> str:
    """``text`` as it reads on this install: unchanged where the console command exists, else naming the window's
    route wherever it names ``kdic-acquire root set`` or ``root show``."""
    if not text or "kdic-acquire" not in text or console_command():
        return text
    for console, window in _PHRASES:
        text = text.replace(console, window)
    return _SHOW.sub(WINDOW_SHOW, _SET.sub(WINDOW_SET, text))
