"""Uncertainty statement and citation sentence (ARCH 4.9; KR-201, KR-225 (c); plan review W10; plan S9 part R, R2;
D-207b). The verified forms name the strict analysis profile, which the record verified, and add that the default
robust profile was checked separately (the author's choice of 24 Nov 2026; unit SCOPE-CITE).

Provenance: written from KDIC_ARCHITECTURE.md 4.9 (specification level); plan S9 part R wrote the sentence from
scope.json; unit FLOOR-KDIC rewrote it for D-207b; no third-party code.

The citation sentence is built from `scope.json`, never fixed text (D-207b): it cites the image sets of
`verified_sets`, grouped by their group (groups sorted, rows in the order of `verified_sets`), counts the other sets
of `sets` as not verified, names the pending groups (`pending`) as pending, and names D-83a's open limitations. A set
is verified when its accuracy checks pass (D-207b); its noise floor is shown beside it in `verify show`'s per-set
lines, not in the citation. Every row and group name comes from scope.json (I7); a set that is not verified is never
cited. A scope.json without `sets` (an older record form) cites no set, as a record without scope.json cites none.
The reader checks `verified_sets` against the sets' own accuracy (unit KDIC-INT-K): it must name, entry for entry and
in order, the row and group of each set of `sets` whose state is "verified" and whose accuracy is "PASS"; a scope.json
whose verified sets disagree with its sets (a set listed that is not verified, one listed twice, one left out) cites
no set and says so, the same safe side.
"""
from __future__ import annotations

from kdic.identity import code_identity
from kdic.verification import DEV_BUILD, IDENTITY_MISMATCH, UNVERIFIED, record_state

GPG_NOTE = "iDICs GPG Ed. 2 §6.2.1 Note 1"
PROFILE_CLAUSE = "with the strict analysis profile"          # the profile the verification record verified
ROBUST_NOTE = ("the default robust analysis profile was checked separately on synthetic bad-image test pictures, "
               "with its failing rows named in its bad-image benchmark record")


def _groups(items) -> str:
    names = [f"{g['group']} ({g['rows']} row{'' if g['rows'] == 1 else 's'})" for g in items]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def _count(n: int, what: str) -> str:
    return f"{n} {what}{'' if n == 1 else 's'}"


def _sets(verified) -> str:
    """'Group X: VD-XX-A, VD-XX-B; Group Y: VD-YY-C': groups sorted, rows in the order given."""
    by_group: dict[str, list[str]] = {}
    for s in verified:
        by_group.setdefault(s["group"], []).append(s["row"])
    return "; ".join(f"{g}: {', '.join(by_group[g])}" for g in sorted(by_group))


def image_sets(scope: dict | None) -> list | None:
    """scope.json's `sets` when it carries both `sets` and `verified_sets` (D-207b); None for an older form."""
    if scope is None or not isinstance(scope.get("sets"), list) or not isinstance(scope.get("verified_sets"), list):
        return None
    return scope["sets"]


def image_set_lines(scope: dict | None) -> list[str]:
    """`verify show`'s per-set lines (D-207b): "image set: <text>", each set's text (its accuracy and its noise floor)
    as scope.json holds it, in the order of `sets`; none for an older form."""
    return [f"image set: {s['text']}" for s in image_sets(scope) or ()]


def citation_sentence(record: dict | None, scope: dict | None = None) -> str:
    from kdic import __version__  # noqa: PLC0415
    from kdic.report.scope import limitations  # noqa: PLC0415
    head = f"K-DIC {__version__} (code identity {code_identity()[:12]})"
    state = record_state(record)
    if state == "none":
        return f"{head}: {DEV_BUILD}."
    rec = f"verification record {record['kvr_id']} (SHA256SUMS sha256 {record.get('sha256sums_sha256')})"
    if state == "mismatch":
        return f"{head}: {UNVERIFIED}: {IDENTITY_MISMATCH} ({rec})."
    if scope is None:
        return f"{head} has {rec}, but no scope.json beside it: no group is cited."
    sets = image_sets(scope)
    if sets is None:
        return f"{head} has {rec}, but its scope.json names no image set: no set is cited."
    verified = scope["verified_sets"]
    if verified != [{"row": s["row"], "group": s["group"]} for s in sets
                    if s["state"] == "verified" and s["accuracy"] == "PASS"]:
        return f"{head} has {rec}, but its scope.json's verified sets disagree with its sets: no set is cited."
    others = sum(1 for s in sets if s["state"] != "verified")
    pending = list(scope.get("pending") or ())
    parts = [f"{head} was verified following {GPG_NOTE} on {_count(len(verified), 'image set')} ({_sets(verified)}) "
             f"{PROFILE_CLAUSE}" if verified
             else f"{head}: no image set is verified in its verification record of the strict analysis profile",
             ROBUST_NOTE]
    if others:
        parts.append(f"{_count(others, 'other image set')} not verified, each named in its verification record with "
                     "its accuracy result")
    if pending:
        parts.append(f"pending: {_groups(pending)}")
    parts.append(rec)
    text = "; ".join(parts) + "."
    lims = limitations(scope)
    return text + (f" Open limitations: {'; '.join(lims)}." if lims else "")
