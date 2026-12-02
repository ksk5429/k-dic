# pykdic-gui: the K-DIC desktop application

`kdic_gui` is the k-dic.exe shell around the K-DIC engine (`pykdic`, import name `kdic`): one window with the
Acquire, Analyse and Help tabs, an About box, and the command `kdic-gui` (`--version`, `--about`, `--smoke`,
`--verify-install`). Lab Release: formal verification in progress.

- Screens are modules in `kdic_gui.screens`, discovered in sorted order (`kdic_gui.shell.registry`): each declares
  `TITLE`, `ORDER` and `create(context) -> QWidget`. A lane adds or replaces a screen module; the shell is not edited.
- `kdic` never imports `kdic_gui` (tests/test_boundaries.py).
- Windows builds (portable zip, per-user installer): `packaging/README.md`.

Copyright (c) 2026 Kyeong-Sun Kim. BSD-3-Clause (LICENSE). Qt and PySide6 are used under the GNU LGPL v3.
