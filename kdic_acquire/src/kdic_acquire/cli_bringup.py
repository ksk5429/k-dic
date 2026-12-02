"""The bring-up commands of kdic-acquire (``cli.main``): the NI USB-6212 read-only bring-up and its clock-tie output
bring-up (D-69c), the a7 II bring-up SA2 (D-69b, D-70a), the a7 II settings listing and the card copy check (D-70b).
Moved out of cli.py (the 400-line limit). Every one writes a lab-hardware record, so its folder follows the root
policy as a run's does, before any device opens (lead ruling 43, AS-01 and AS-02)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .cli_out import _camera_control, _notes, _print
from .devices import DeviceLost
from .plan import session_problem
from .record import SESSION_FIX, SESSION_NEXT
from .refusal import CAMERA_CONNECT_FIX, refuse
from .roots import RootPolicy


BRINGUP_USAGE = ("bring-up exists for ni_usb6212 (read-only, confirmed with --read-only), for usb6212-tie (the "
                 "clock-tie output on port1/line0, D-69c, confirmed with --tie-wired) and for sony_a7ii (SA2: "
                 "releases on the real a7 II, D-69b)")


CARD_FIX = ("Give the folder of a K-DIC record of the a7 II (sealed or incomplete) and a folder on the camera's card in "
            "the PC's card reader, for example D:/DCIM.")


def _policy(a: argparse.Namespace) -> RootPolicy:
    """The command's root policy (``cli.main`` sets it; this PC's own otherwise), read once per command."""
    if getattr(a, "root_policy", None) is None:
        a.root_policy = RootPolicy.default()
    return a.root_policy


def _lab_root(a: argparse.Namespace) -> tuple[Path, dict]:
    """The records folder of a bring-up record (a lab-hardware record): under this PC's lab records folder (the
    default when --root is not given), never a record or inside one, with a session that names the folder only
    (FR-033, D-105b, D-44b; AS-01, AS-02); and the note of where it comes from, for the record's manifest (W-G2).
    ``cli.main`` sets the policy; the bring-up gets it too and checks the root again before its writer, which never
    creates it (items 1 and 2 of ROOTS round 3)."""
    if session_problem(a.session):
        raise refuse("R-ROOT", session_problem(a.session), fix=SESSION_FIX, next_step=SESSION_NEXT)
    policy = _policy(a)
    root = policy.resolve("lab", a.root, "physical")
    return root, policy.root_note(root, given=a.root is not None)


def cmd_tie_bringup(a: argparse.Namespace) -> int:
    """D-69c: DO writes on port1/line0 only, read back on ai7, after the wiring of TIE_WIRING.md is confirmed."""
    if not a.tie_wired or a.read_only:
        _print("usb6212-tie writes the tie line, so it is never --read-only; confirm the wiring of "
               "validation/monitor_speckle/TIE_WIRING.md (P1.0 to AI 7, AI 15 to D GND, nothing else) with "
               "--tie-wired")
        return 2
    root, note = _lab_root(a)
    from .ni.tiebringup import tie_bringup
    res = tie_bringup(root, device=a.device or "Dev1", session=a.session, do_line=a.do_line,
                      ai_channel=a.ai_channel, ao_channels=tuple(a.ao), n_edges=a.edges, gap_s=a.gap,
                      command=" ".join(["kdic-acquire", *a.argv]), root_note=note, root_policy=_policy(a))
    _print(f"tie bring-up {'PASSED' if res.passed else 'FAILED'}: {res.reason}")
    _print(f"record {res.state}: {res.path}")
    return 0 if res.passed and res.state == "sealed" else 1


def cmd_a7ii_bringup(a: argparse.Namespace) -> int:
    """SA2 (D-69b, D-70a): settings writes and releases on the real a7 II; the go-ahead comes only from
    kdic_acquire.approvals."""
    from .sony import bringup as sb
    if a.read_only or a.tie_wired:
        _print("the sony_a7ii bring-up releases the shutter, so it is never --read-only; for a read-only identity "
               "use `kdic-acquire check sony_a7ii`")
        return 2
    try:
        plan = sb.BringupPlan(shutter_s=sb.parse_shutter(a.shutter), f_number=a.f_number, iso=a.iso,
                              writes=() if a.no_write else sb.DEFAULT_WRITES, probe=not a.no_probe)
        if not 1 <= a.releases <= sb.MAX_RELEASES:
            raise ValueError(f"--releases must be 1 to {sb.MAX_RELEASES}, got {a.releases}")
    except ValueError as exc:
        _print(f"error: {exc}")
        return 2
    try:
        root, note = _lab_root(a)
        res = sb.bringup(root, releases=a.releases, plan=plan, session=a.session,
                         command=" ".join(["kdic-acquire", *a.argv]), root_note=note, root_policy=_policy(a))
    except DeviceLost as exc:
        _print(f"the camera did not answer ({exc}); no record was made. Fix: {CAMERA_CONNECT_FIX}")
        _notes(exc)
        return 1
    _print(f"SA2 bring-up record {'sealed' if res.state == 'sealed' else 'INCOMPLETE'}: {res.path}"
           + (f" ({res.reason})" if res.reason else ""))
    _print(f"  {'PASSED' if res.passed else 'NOT PASSED'}")
    if res.refusal:
        r = res.refusal
        _print(f"  REFUSED {r['rule_id']}: {r['cause']} Fix: {r['fix']} Next: {r['next']}")
    for c in res.capabilities:
        _print(f"  {c['verdict']:<9} {c['name']}  ({c['evidence']})")
    _camera_control(res.camera_control)
    return 0 if res.state == "sealed" and res.passed else 1


def cmd_camera_settings(a: argparse.Namespace) -> int:
    """D-70a: every setting the a7 II reports, whether it declares it settable and its allowed values; no plan, no
    settings write (the handshake's PriorityMode only), into a lab-hardware record (D-44a, D-105b)."""
    from .sony import showsettings
    if a.backend not in ("sony_a7ii", "a7ii"):
        _print("camera-settings exists for sony_a7ii only")
        return 2
    try:
        root, note = _lab_root(a)
        res = showsettings.show_settings(root, session=a.session, command=" ".join(["kdic-acquire", *a.argv]),
                                         root_note=note, root_policy=_policy(a))
    except DeviceLost as exc:  # a record opened before the body stopped answering is marked incomplete
        _print(f"the camera did not answer ({exc}). Fix: {CAMERA_CONNECT_FIX}")
        _notes(exc)
        return 1
    if a.json:
        _print(json.dumps({"record": str(res.path), "state": res.state, "properties": res.rows,
                           "camera_control": res.camera_control}, indent=2))
    else:
        _print(showsettings.table(res.rows))
        _print(f"record {res.state}: {res.path}")
        _camera_control(res.camera_control)
    return 0 if res.state == "sealed" else 1


def cmd_card_check(a: argparse.Namespace) -> int:
    """D-70b: did the camera keep a copy of a record's images on its own card? Read from the card in the PC's card
    reader (never through the camera), into a new lab-hardware record."""
    from .sony import cardcheck
    try:
        root, note = _lab_root(a)
        res = cardcheck.card_check(a.record, a.card, root=root, session=a.session,
                                   command=" ".join(["kdic-acquire", *a.argv]), root_note=note,
                                   root_policy=_policy(a))
    except ValueError as exc:  # no record, or no card folder: refused before any record is made (AS-10)
        raise refuse("R-FORM", str(exc), fix=CARD_FIX) from None
    k = res.n_unread  # images whose notes could not be read are in the record too, unchecked (review round 2, CR2-1)
    m = res.n_nameless  # and images whose notes give no usable camera file name or sha256 (review round 3, CR3-1)
    if k and m:
        why = f"{k} image note{'s' if k > 1 else ''} could not be read, {m} {'give' if m > 1 else 'gives'} " \
              f"{cardcheck.NO_NAME}"
    elif k:
        why = f"{'their image notes' if k > 1 else 'its image note'} could not be read"
    else:
        why = f"{'their image notes give' if m > 1 else 'its image note gives'} {cardcheck.NO_NAME}"
    not_read = f" ({k + m} not checked: {why})" if k or m else ""
    _print(f"card copy: {res.answer}; {res.n_found} of {res.n_images + k + m} images found on the card{not_read}, "
           f"{res.n_identical} identical to the transferred file")
    v = res.card or {}
    _print(f"card read: label {v.get('label') or 'none'}, {v.get('file_system')}, "
           + (f"{v['capacity_bytes'] / 1e9:.1f} GB, " if v.get("capacity_bytes") else "")
           + f"{v.get('drive_type')} drive at {v.get('root')}" if v.get("read") else "card read: not identified")
    _print(f"record {res.state}: {res.path}")
    return 0 if res.state == "sealed" else 1


def cmd_bringup(a: argparse.Namespace) -> int:
    if a.backend in ("sony_a7ii", "a7ii"):
        return cmd_a7ii_bringup(a)
    if a.backend == "usb6212-tie":
        return cmd_tie_bringup(a)
    if a.backend != "ni_usb6212" or not a.read_only or a.tie_wired:
        _print(BRINGUP_USAGE)
        return 2
    root, note = _lab_root(a)
    from .ni.bringup import bringup
    folder = bringup(root, device=a.device or "Dev1", session=a.session,
                     command=" ".join(["kdic-acquire", *a.argv]), root_note=note, root_policy=_policy(a))
    _print(f"bring-up record sealed: {folder}")
    return 0
