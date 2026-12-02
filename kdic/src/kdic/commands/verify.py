"""`k-dic verify show | self | check RECORD`: the verification record this build cites, the self-test on the
packaged fixture and the check of a record folder (ARCH 5.2; KR-225, KR-154; plan S9 part R, R4).

Provenance: written from KDIC_ARCHITECTURE.md 4.9 and 5.2 (specification level); `self` and `check` by S9 part R
from plans/S8_S9_TRACKS.md R4; no third-party code.
"""
from __future__ import annotations

import sys

from kdic.verification import check_text, selftest, show

COMMAND = "verify"
API = ("verify_show",)
HELP = "show the verification record this build cites, run the self-test, or check a record folder"
EXIT_FAILED = 1


def verify_show() -> str:
    return show()


def add_parser(sub) -> None:
    p = sub.add_parser(COMMAND, help=HELP)
    actions = p.add_subparsers(dest="verify_command", required=True)
    actions.add_parser("show", help="print the record and the scope guard of this build")
    actions.add_parser("self", help="run the self-test on the packaged fixture (identity, determinism, golden)")
    check = actions.add_parser("check", help="name every mismatch of a verification record folder")
    check.add_argument("record", metavar="RECORD", help="a record folder (record.json, SHA256SUMS, scope.json)")


def run(args) -> int:
    if args.verify_command == "show":
        print(verify_show())
        return 0
    try:
        ok, text = selftest() if args.verify_command == "self" else check_text(args.record)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"k-dic verify {args.verify_command}: {exc}", file=sys.stderr)
        return EXIT_FAILED
    print(text)
    return 0 if ok else EXIT_FAILED
