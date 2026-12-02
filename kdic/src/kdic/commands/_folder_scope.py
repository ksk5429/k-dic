"""The scope state of a run folder (unit SCOPE-GUARD): `folder_scope(run_dir)`, which SCOPE-LINE puts on every
console, run record and export, and `scope_state`, the ONE computation of the state from the parts read that it and
`k-dic report` (`commands.report.report_for_run`) share, so both give one answer for one folder.

Provenance: written by the SCOPE-GUARD builder from its brief (sections 5 and 6) over R1's `report.scope.run_scope`;
no third-party code. Public as `kdic.commands.report.folder_scope` (report.py re-exports it: report.py would pass
400 lines with it, KR-155). The folder's files are read with report.py's own readers (`_read`, `_applied_rule`).

`scope_state` gives `run_scope` the run's analysis profile (`kdic.analysis_profile`), the acceptance its result file
records (R-KACC's (B); a result file that provenance.json's outputs name and that is missing or cannot be read passes
a value that fails R-KACC's condition (2), so the run is compared by value; a run with no such file by design passes
None, so condition (1) decides alone), its code identity (`code.code_identity`; a null or missing block stays None)
and its record class (provenance.json's record block, or NON-RECORD for an execution profile other than "reference",
the two conditions `_refuse_non_record` refuses on).

`folder_scope` is total. Without a matching record (`verification.record_state`) it returns `run_scope`'s state for
that record before it opens any file of the folder. With one, an unfinished run folder (no manifest, and
cancelled.json, an error recorded in error.json, or the run index: what a cancel, an error, or a crash or power cut
leaves) is "outside" with ONE reason, `UNFINISHED_REASON` with the report's own state words, before any other file is
read; `scope_state` gives the same answer, so `k-dic report` of such a folder reads it too (unit SCOPE-FOLDER). A
folder with none of the run store's files is read as before. It never raises on what the folder holds: a
settings.json or provenance.json that is missing, unreadable or not a JSON object, settings that do not load, or a
block of the wrong type give "outside" with ONE reason, `report.scope.UNREADABLE_REASON`, in plain words (no path,
no traceback). A NON-RECORD folder is outside with `NON_RECORD_REASON`, never inside; it is not refused (that stays
the report's).

Unit SCOPE-LINE-2: one `folder_scope` call hashes the installed package once (`identity.one_identity`); the build's
scope.json that does not load is "outside" with UNREADABLE_REASON (`build_scope`, which a run's own scope state
shares), so no command ends in its error; an error.json's reason enters the state as one bounded line
(`report.error_state`).
"""
from __future__ import annotations

import warnings
import zlib
from pathlib import Path

from kdic.identity import one_identity
from kdic.io import runstore
from kdic.report.scope import OUTSIDE, UNREADABLE_REASON, ScopeState, run_scope
from kdic.settings import AnalysisSettings, GPGRuleWarning

# what a result file that should exist and could not be read passes as the applied acceptance: a recorded rule of
# no state, which fails R-KACC's condition (2)
UNREAD_ACCEPTANCE = {"state": None}
UNFINISHED_REASON = "this run folder {state}"          # {state}: the report's own state words (report.py)


def _report():
    from kdic.commands import report  # noqa: PLC0415  (report.py imports this module)
    return report


def _bad(rep) -> tuple[type[BaseException], ...]:
    """What reading the folder's files may raise: report.py's `_UNREADABLE`, a wrong-typed block, an empty result file
    (np.load: EOFError, what a crash or power cut mid-write leaves), a too deeply nested JSON (RecursionError) and a
    result file damaged inside its compressed data (zlib.error)."""
    return (*rep._UNREADABLE, TypeError, AttributeError, EOFError, RecursionError, zlib.error)


def _named(prov: dict, name: str) -> bool:
    """True when provenance.json's outputs list the file `name` (the run wrote it)."""
    outputs = prov.get("outputs")
    files = outputs.get("files") if isinstance(outputs, dict) else None
    return isinstance(files, list) and any(isinstance(f, dict) and f.get("path") == name for f in files)


def _scope_acceptance(root: Path, prov: dict, rule):
    """R-KACC's (B): the acceptance the result file records (`rule`, read by the caller when it has it)."""
    if rule is not None:
        return rule
    rep = _report()
    if not (root / rep.RESULT_NPZ).is_file():
        return UNREAD_ACCEPTANCE if _named(prov, rep.RESULT_NPZ) else None
    try:
        return rep._applied_rule(root)
    except _bad(rep):
        return UNREAD_ACCEPTANCE


def _record_class(prov: dict):
    """The record block as `_refuse_non_record` reads it; an execution profile other than "reference" is NON-RECORD."""
    block = prov.get("record", {})
    if block.get("class") != "RECORD":
        return block
    profile = prov.get("environment", {}).get("profile", "reference")
    return block if profile == "reference" else {"class": "NON-RECORD", "reasons": [f"execution profile {profile!r}"]}


def _unfinished(root: Path) -> str | None:
    """The report's state words of an unfinished run folder, in `_refuse_unfinished`'s order, or None: a folder that
    is not a directory or holds its manifest is complete, and one with none of the run store's files (made by hand)
    is read as before."""
    rep = _report()
    if not root.is_dir() or (root / runstore.MANIFEST).is_file():
        return None
    if (root / rep.CANCELLED).is_file():
        return rep.CANCELLED_STATE
    reason = runstore.run_error(root)
    if reason:
        return rep.error_state(reason)
    return rep.CRASH_STATE if (root / runstore.INDEX).is_file() else None


def _unfinished_state(root: Path, record: dict) -> ScopeState | None:
    """The "outside" state with ONE reason, `UNFINISHED_REASON`, of an unfinished folder (a matching `record`), or
    None."""
    state = _unfinished(root)
    if state is None:
        return None
    reason = UNFINISHED_REASON.format(state=state)
    return ScopeState("outside", f"{OUTSIDE}: {reason}", (reason,), record["kvr_id"], ())


def scope_state(root: Path, prov: dict, applied, rule, record, scope) -> ScopeState:
    """The run's scope state from the parts read: provenance.json `prov`, the applied settings, the result file's
    acceptance `rule` (None: not read, or none recorded), the build's record and scope.json."""
    from kdic.analysis_profile import analysis_profile  # noqa: PLC0415
    from kdic.verification import record_state  # noqa: PLC0415
    unfinished = _unfinished_state(Path(root), record) if record_state(record) == "matched" else None
    if unfinished is not None:
        return unfinished
    code = prov.get("code")
    return run_scope(applied, record=record, scope=scope, pattern=(prov.get("inputs") or {}).get("pattern"),
                     profile=analysis_profile(root), applied_acceptance=_scope_acceptance(root, prov, rule),
                     run_identity=code.get("code_identity") if isinstance(code, dict) else None,
                     record_class=_record_class(prov))


def _unreadable(what: str, record: dict) -> ScopeState:
    reason = UNREADABLE_REASON.format(what=what)
    return ScopeState("outside", f"{OUTSIDE}: {reason}", (reason,), record["kvr_id"], ())


# what a scope.json that does not load is, in the state (first match; UnicodeDecodeError is a ValueError)
_SCOPE_FILE = ((UnicodeDecodeError, "is not UTF-8 text"), (ValueError, "is not valid JSON"),
               (RecursionError, "is nested too deeply"), (OSError, "could not be opened"))


def build_scope(record: dict) -> tuple[dict | None, ScopeState | None]:
    """(the installed build's scope.json, None), or (None, the "outside" state of a scope.json that does not load) for
    the matching `record`: `folder_scope` and a run's own scope state (`_analyse_folder._scope`) read it here."""
    from kdic.verification import load_scope  # noqa: PLC0415
    try:
        return load_scope(), None
    except (OSError, ValueError, RecursionError) as exc:
        why = next(w for t, w in _SCOPE_FILE if isinstance(exc, t))
        return None, _unreadable(f"the installed build's scope.json {why}", record)


def _document(root: Path, name: str) -> tuple[dict | None, str | None]:
    """(the JSON object of the folder's file `name`, None) or (None, what could not be read)."""
    try:
        doc = _report()._read(root, name)
    except FileNotFoundError:
        return None, f"{name} not found"
    except UnicodeDecodeError:
        return None, f"{name} is not UTF-8 text"
    except ValueError:
        return None, f"{name} is not valid JSON"
    except RecursionError:
        return None, f"{name} is nested too deeply"
    except OSError:
        return None, f"{name} could not be opened"
    return (doc, None) if isinstance(doc, dict) else (None, f"{name} is not a JSON object")


def _quiet(build, arg):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", GPGRuleWarning)          # the run's own settings: warned when it was made
        return build(arg)


def folder_scope(run_dir) -> ScopeState:
    """The scope state of the run folder `run_dir` (module docstring); never raises on what the folder holds. The
    package is hashed once per call (`one_identity`)."""
    from kdic.verification import load_record, record_state  # noqa: PLC0415
    with one_identity():
        record = load_record()
        if record_state(record) != "matched":
            return run_scope(None, record=record)          # "none" or "mismatch": nothing of the folder is read
        root, rep = Path(run_dir), _report()
        try:
            unfinished = _unfinished_state(root, record)
        except RecursionError:                             # a too deeply nested error.json (`runstore.run_error`)
            return _unreadable("error.json is nested too deeply", record)
        if unfinished is not None:
            return unfinished
        configured, why = _document(root, "settings.json")
        prov, why = (None, why) if why is not None else _document(root, "provenance.json")
        if why is not None:
            return _unreadable(why, record)
        bad = _bad(rep)
        try:
            _quiet(AnalysisSettings.from_document, configured)
        except bad:
            return _unreadable("settings.json does not load", record)
        try:
            applied = _quiet(AnalysisSettings.from_dict,
                             prov.get("settings", {}).get("effective") or configured["settings"])
        except bad:
            return _unreadable("provenance.json settings.effective does not load", record)
        scope, unloadable = build_scope(record)
        if unloadable is not None:
            return unloadable
        try:
            return scope_state(root, prov, applied, None, record, scope)
        except bad:
            return _unreadable("provenance.json holds a block of the wrong type", record)
