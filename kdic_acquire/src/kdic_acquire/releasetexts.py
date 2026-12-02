"""The release label and the engine version a record states when its plan does not state its labels, read from their
one source, kdic.release and kdic (lead ruling 78 (c)), never retyped here; the build label keeps D-59d's form, "K-DIC
<engine version> acquisition preview" (lead ruling 82 (c)). kdic_acquire never imports kdic (test_boundaries), so
they are read in a child interpreter (python -I), as the a7 II bring-up reads kdic.io (sony.bringup.BOUNDARY), once
per process. The window's plans state both labels, so a frozen build never needs this and never starts a child.
"""
from __future__ import annotations

import functools
import json
import subprocess
import sys

from .refusal import refuse

_CHILD = ("import json, kdic, kdic.release as r; "
          "print(json.dumps({'label': r.LABEL, 'version': kdic.__version__}))")
_FIX = ("State the plan's build_label and release_label, or run kdic-acquire where the engine (kdic) is installed: "
        "the labels are read from kdic.release.")


def read_release_texts(python: str) -> dict[str, str]:
    """{label, version} from kdic.release and kdic, read by ``python -I`` in a child process; refused in words when the
    child cannot read them."""
    if getattr(sys, "frozen", False):
        raise refuse("R-FORM", "the plan states no build or release label, and a frozen build does not read "
                               "kdic.release in a child interpreter.", fix=_FIX)
    try:
        cp = subprocess.run([python, "-I", "-c", _CHILD], capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise refuse("R-FORM", f"kdic.release could not be read ({type(exc).__name__}: {exc}).", fix=_FIX) from None
    if cp.returncode != 0:
        last = (cp.stderr.strip().splitlines() or ["no message"])[-1]
        raise refuse("R-FORM", f"kdic.release could not be read here ({last}).", fix=_FIX)
    return json.loads(cp.stdout)


@functools.cache
def release_texts() -> dict[str, str]:
    return read_release_texts(sys.executable)


def default_build_label() -> str:
    """The build label of a plan that states none: D-59d's preview name with the engine's version."""
    return f"K-DIC {release_texts()['version']} acquisition preview"


def default_release_label() -> str:
    return release_texts()["label"]
