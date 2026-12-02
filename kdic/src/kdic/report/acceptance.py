"""The acceptance a run applied, as the run report and every printed record state it (lead ruling 13 of
plans/S7_LAB_TRACKS.md; ANALYSE review R1-W3; KR-026).

Provenance: written by the S7 builder (pre-landing round) from lead ruling 13 and core/accept.py's `AcceptanceRule`
(specification level); no third-party code.

A run may apply another acceptance than its settings state: with the acceptance origin "default" it takes the
provisional default k_acc of validation/criteria/provisional/s6_k_acc.json (KR-026), and without a noise estimate
the fixed ZNCC fallback (ARCH 6.1). The applied rule is the result's `acceptance` block (`AcceptanceRule.to_dict()`,
one document, or {"per_frame": [...]} when the frames differ), which every exported file carries in its meta
(`kdic.io.export`). These functions state it with its status (`state`) and basis (`source`), and, when the configured
acceptance differs, both and the difference (in the exported files too, lead ruling 25 (i)). They never state a
configured value the run did not use, and never one threshold of a gated rule as applied: a gated rule is stated
with both thresholds, its gate and the count (lead ruling 72 (d)).
"""
from __future__ import annotations

import dataclasses
from typing import Mapping

STATUS = {"PROVISIONAL": ("PROVISIONAL (from theory; kept by the second calibration run on synthetic images; not "
                          "checked on real photos)"),                    # the author's words (D-251, line 1)
          "settings": "as configured",
          "fallback": "fallback (ARCH 6.1)", "mutant": "mutant (NON-RECORD)", "FROZEN": "frozen (defaults_v0.1)"}
ROW = "kdic.acceptance"
APPLIED_NOTE = "applied by the run (lead ruling 13)"      # the row's note, never its provenance (T7-13)


def describe(rule: Mapping) -> str:
    """The rule in the words of `Acceptance.describe()`: 'noise-referenced, k_acc = 1.83 (ARCH 6.1)', 'ZNCC >= 0.9'.
    A gated rule whose two thresholds differ states both and the gate (lead ruling 72 (d), CW-2), and, where its
    document holds gated_points and judged_points, which threshold judged how many of the converged points; a
    per-frame rule (`_frames`: its "counts" are the run's) states the run's count without assigning the other frames'
    points to a threshold."""
    if rule.get("rule") == "zncc":
        return f"ZNCC >= {rule.get('tau')}"
    k, k0, gate = rule.get("k_acc"), rule.get("k_acc_ungated"), rule.get("noise_share_gate")
    if gate is None or k0 is None or k0 == k:
        return f"noise-referenced, k_acc = {k} (ARCH 6.1)"
    head = f"noise-referenced, gated at noise_share > {gate}: k_acc = {k}"
    run = rule.get("counts")
    g, n = (rule if run is None else run).get("gated_points"), (rule if run is None else run).get("judged_points")
    if g is None or n is None:
        return f"{head} above the gate, {k0} elsewhere (ARCH 6.1)"
    if run is not None:
        return (f"{head} above the gate, {k0} elsewhere; {g} of the run's {n} converged points lie above the gate "
                "(ARCH 6.1)")
    return f"{head} for the {g} of {n} converged points above the gate, {k0} for the other {n - g} (ARCH 6.1)"


def stated(block: Mapping) -> str:
    """The applied rule of a result's `acceptance` block in one line, one rule per distinct frame group (RT-1)."""
    return "; ".join(f"{label}{describe(rule)}" for label, rule in _frames(block))


def _frames(block: Mapping) -> list[tuple[str, Mapping]]:
    """(frames label, rule) for each distinct applied rule, in frame order; a per-frame rule carries the run's counts
    under "counts" (lead ruling 72 (d))."""
    if "per_frame" not in block:
        return [("", block)]
    groups: list[tuple[list[int], Mapping]] = []
    for f, rule in enumerate(block["per_frame"], 1):
        for frames, seen in groups:
            if seen == rule:
                frames.append(f)
                break
        else:
            groups.append(([f], rule))
    counts = {k: block[k] for k in ("gated_points", "judged_points") if k in block}
    return [(f"frame{'s' if len(fr) > 1 else ''} {', '.join(map(str, fr))}: ", {**rule, "counts": counts})
            for fr, rule in groups]


def _difference(configured: str, rule: Mapping) -> str:
    applied = describe(rule)
    if rule.get("state") == "PROVISIONAL":
        why = ("the acceptance origin is \"default\", so the run takes K-DIC's provisional default k_acc (KR-026); "
               "state the origin \"user\" to apply the configured value")                    # D-251, line 2
    elif rule.get("state") == "FROZEN":
        why = ("the acceptance origin is \"default\", so the run takes K-DIC's frozen default rule (defaults_v0.1, "
               "KR-026); state the origin \"user\" to apply the configured value")
    elif rule.get("state") == "fallback":
        why = "no noise estimate exists, so the run uses the fixed ZNCC fallback (ARCH 6.1)"
    else:
        why = str(rule.get("source"))
    return f"the run applied {applied}, not the configured {configured}: {why}"


def _text(rule: Mapping, configured: str | None, origin: str | None) -> str:
    text = f"{describe(rule)}; status {_status(rule)}; basis {rule.get('source')}"
    bare = describe({k: v for k, v in rule.items() if k not in ("gated_points", "judged_points", "counts")})
    if configured is not None and bare != configured:              # the rule's own words, without the run's count
        text += f"; configured: {configured} ({origin}); difference: {_difference(configured, rule)}"
    return text


def applied(block: Mapping, configured: str | None = None, origin: str | None = None) -> str:
    """The exported files' stamp: the applied rule(s) with status and basis and, given the configured acceptance (its
    words and its origin), '; configured: ... (origin); difference: ...' after each rule that differs from it, as
    `statement` gives them (lead ruling 25 (i)); configured None: the applied rule(s) alone."""
    return " | ".join(f"{label}{_text(rule, configured, origin)}" for label, rule in _frames(block))


def _status(rule: Mapping) -> str:
    state = str(rule.get("state"))
    return STATUS.get(state, state)


def statement(configured: str, origin: str, block: Mapping | None) -> list[str]:
    """One sentence per distinct applied rule: 'applied: ...; status ...; basis ...', then, when the configured
    acceptance (its words and its origin) differs, '; configured: ... (origin); difference: ...'. block None: the run
    folder records no applied rule (written before this release); the configured value is then not claimed."""
    if block is None:
        return [f"applied: not recorded in this run folder; configured: {configured} ({origin}), which the run may "
                "not have applied (lead ruling 13)"]
    return [f"{label}applied: {_text(rule, configured, origin)}" for label, rule in _frames(block)]


def applied_row(row, configured: str, origin: str, block: Mapping | None):
    """The Table 6.2 row `kdic.acceptance` (a `gpg_tables.Row`) restated with the applied acceptance. The row keeps
    the provenance its value has (one of table62.schema.json's: 'default (not justified)' while the scalar default
    stands, 'user' or 'advisor' when stated); the restatement is named in its `note` (lead ruling 170, T7-13)."""
    if block is None:
        return dataclasses.replace(row, value=" | ".join(statement(configured, origin, block)))
    note = APPLIED_NOTE if not row.note else f"{row.note}; {APPLIED_NOTE}"
    return dataclasses.replace(row, value=" | ".join(statement(configured, origin, block)), note=note)


def with_applied(rows, configured: str, origin: str, block: Mapping | None) -> tuple:
    """Table 6.2 rows with the `kdic.acceptance` row restated (`applied_row`); the other rows unchanged."""
    return tuple(applied_row(r, configured, origin, block) if r.row == ROW else r for r in rows)
