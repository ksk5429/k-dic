"""Screens of the kdic-gui.exe window, one module (or package) per tab (see kdic_gui.shell.registry).

Lab Release 1.0 lanes fill these: Acquire (lane ACQ, spec 001), Analyse (lane GUI, spec 002), Help (lanes GUI and
DOC). Each screen builds its widgets inside `create(context)` and calls the engine only through `kdic.api`.
"""
