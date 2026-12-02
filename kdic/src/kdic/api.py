"""Public API registry: the names that `commands/*.py` declare in `API` (ARCH 3, 5.1), then the facade the GUI
imports (spec 002 plan, lead rulings 1-2; contracts/kdic_engine_api.md).

The analysis profile (D-167a; `kdic.robust.profile`): the library's default is STRICT. `kdic.analyse`,
`run_analysis` and `solve_points` run the strict profile unless the call names profile="robust". The user entry
points default to ROBUST: `k-dic analyse` and `k-dic run` without --profile, and the window's runs, which name the
robust profile to this API. A script that wants what a user gets names profile="robust".

Provenance: written from KDIC_ARCHITECTURE.md 3 (plan review W12); the facade names by the lane API builder; no
third-party code. The command names are registered first and unchanged; a facade name never shadows one
(`register` raises `RegistryError`), so `kdic.analyse` stays S7's function and the facade adds `run_analysis` and
`check_run` beside it.
"""
from __future__ import annotations

from typing import Mapping

import kdic.api_inputs as api_inputs        # by full name, not through kdic.__getattr__ (lead ruling 60 (e))
import kdic.api_refusals as api_refusals
import kdic.api_run as api_run
import kdic.core.accept as core_accept
import kdic.core.frame_report as core_frame_report
import kdic.core.reference_schedule as core_reference_schedule
import kdic.flag_words as flag_words
from kdic.commands import RegistryError, discover

__all__: list[str] = []
_owners: dict[str, str] = {}

for _module in discover():
    for _name in _module.API:
        globals()[_name] = getattr(_module, _name)
        __all__.append(_name)
        _owners[_name] = _module.__name__


def register(names: Mapping[str, object], owners: Mapping[str, str]) -> None:
    """Add facade `names` to this module and `__all__`; a name that `owners` already holds is refused."""
    clash = sorted(set(names) & set(owners))
    if clash:
        raise RegistryError(f"facade name(s) {clash} are already declared by {[owners[n] for n in clash]}; the "
                            "facade never shadows a command module's name")
    for name, obj in names.items():
        globals()[name] = obj
        __all__.append(name)


FACADE = {
    api_refusals: ("Refusal", "SeriesRefused", "RunRefused"),
    api_inputs: ("open_series", "preview_points", "advisor_noise", "StrainSpec", "release_info", "RefusedError",
                 "STATUS_NAMES"),     # Cancelled and FieldProgress: S7's commands/analyse.API (registered above)
    api_run: ("check_run", "run_analysis", "strain", "noise_floor", "replay_run"),
    core_accept: ("default_acceptance_rule",),    # K-DIC's default acceptance rule, read-only (lead ruling 90 (a))
    core_reference_schedule: ("default_update_rule",),   # the default update rule, read-only (unit FRZ-KACC-V)
    core_frame_report: ("frame_reports", "FrameReport", "flag_names"),   # finished frames, read-only (RQ7b)
}
# Whole light modules the window reads through its backend, by one facade name each: the register of the flag
# bits' classes and words (kdic.flag_words; lead ruling 251 (b)1, lead ruling 1: the backend is the only door)
MODULES = {"flag_register": flag_words}
register({**{n: getattr(m, n) for m, names in FACADE.items() for n in names}, **MODULES}, _owners)
refusal_from_engine = api_refusals.refusal_from_engine
RULES = api_refusals.RULES
