"""The command line of kdic-acquire (``cli.main``): its subcommands and options. Moved out of cli.py (the 400-line
limit), unchanged; ``cli._parser`` is this ``_parser``."""
from __future__ import annotations

import argparse


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="kdic-acquire", description="K-DIC acquisition core (Lab Release preview)")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("list", help="list device backends, their availability and devices")
    s.add_argument("--json", action="store_true")
    s.add_argument("--show-serial", action="store_true")
    s = sub.add_parser("check", help="identify one device read-only and show its capability card")
    s.add_argument("backend")
    s.add_argument("--device")
    s.add_argument("--json", action="store_true")
    s.add_argument("--show-serial", action="store_true")
    s = sub.add_parser("plan-template", help="print a run plan to edit")
    g = s.add_mutually_exclusive_group()
    g.add_argument("--training", action="store_true")
    g.add_argument("--lab", action="store_true")
    g.add_argument("--timed", action="store_true",
                   help="a timed (continuous) plan: photos at rest, the operator's Enter together with the testing "
                        "machine's Start, then one photo every --every seconds (the 11 Nov 2026 pulls; X4-CONT)")
    s.add_argument("--simulated", action="store_true",
                   help="--timed: the same plan on the simulated camera in Training (a rehearsal without hardware)")
    s.add_argument("--every", type=float,
                   help="--timed: seconds from one photo to the next, counted from the start mark (default 14.6; "
                        "not below the camera's cycle at the planned shutter with the exposure check: 5.3 s on the "
                        "a7 II at 1/2 s)")
    s.add_argument("--photos", type=int, help="--timed: the photos after the start mark (default 35)")
    s.add_argument("--duration", type=float,
                   help="--timed: in place of --photos, the length in seconds (photos at 0, T, 2T, ... within it)")
    s.add_argument("--reference", type=int, help="--timed: the photos at rest before the start mark (default 3)")
    s.add_argument("--speed", type=float,
                   help="--timed: the speed set on the testing machine in mm/min, as the operator states it "
                        "(no default: type it, for example 2 for the 11 Nov 2026 pulls; K-DIC neither reads nor drives "
                        "the machine)")
    s.add_argument("--sensor-log", action="store_true",
                   help="the DAQ logs a named sensor beside the photos (analog inputs only, host clock, no tie)")
    s = sub.add_parser("run", help="check and run a planned acquisition")
    g = s.add_mutually_exclusive_group(required=True)
    g.add_argument("--plan")
    g.add_argument("--training", action="store_true")
    s.add_argument("--root")
    s.add_argument("--auto-continue", action="store_true", help="continue at operator steps without asking")
    s.add_argument("--virtual-clock", action="store_true", help="simulated time (fakes only; for tests)")
    s.add_argument("--images-per-step", type=int, default=3)
    s.add_argument("--interval", type=float, default=0.5)
    s.add_argument("--json", action="store_true")
    s = sub.add_parser("verify", help="verify a record (sealed, incomplete, damaged) and show its clock tie")
    s.add_argument("folder")
    s.add_argument("--json", action="store_true")
    s = sub.add_parser("recover", help="write the checksum list of an interrupted record (it stays incomplete)")
    s.add_argument("folder")
    s = sub.add_parser("copy", help="copy a record to a second disk and verify the copy")
    s.add_argument("folder")
    s.add_argument("dest_root")
    s = sub.add_parser("bringup", help="NI USB-6212 bring-ups into a lab-hardware record: read-only (ni_usb6212 "
                                       "--read-only) or the clock-tie output (usb6212-tie --tie-wired, D-69c)")
    s.add_argument("backend", help="ni_usb6212 (read-only), usb6212-tie (DO writes on port1/line0 only) or sony_a7ii "
                                   "(SA2: releases on the real a7 II; the go-ahead only from kdic_acquire.approvals)")
    s.add_argument("--device")
    s.add_argument("--root", help="a folder under this PC's lab records folder (default: that folder; "
                                   "`kdic-acquire root show`)")
    s.add_argument("--session", default="s53")
    s.add_argument("--read-only", action="store_true", help="ni_usb6212: reads only")
    s.add_argument("--tie-wired", action="store_true",
                   help="usb6212-tie: the wiring of validation/monitor_speckle/TIE_WIRING.md is in place")
    s.add_argument("--do-line", default="port1/line0", help="usb6212-tie: only port1/line0 is accepted")
    s.add_argument("--ai-channel", default="ai7", help="usb6212-tie: only ai7 is accepted")
    s.add_argument("--ao", action="append", default=[], help="usb6212-tie: any analog output is refused")
    s.add_argument("--edges", type=int, default=20, help="usb6212-tie: edges in the pulse train (even, 2-100)")
    s.add_argument("--gap", type=float, default=0.5, help="usb6212-tie: seconds between edges (0.1-5)")
    s.add_argument("--releases", type=int, default=3, help="sony_a7ii (SA2, D-69b): releases on the real body, 1-10")
    s.add_argument("--shutter", default="1/15", help="sony_a7ii: the planned shutter (written where the camera "
                                                     "accepts it, D-70a, then read back)")
    s.add_argument("--f-number", type=float, default=8.0, help="sony_a7ii: the planned F-number")
    s.add_argument("--iso", type=int, default=100, help="sony_a7ii: the planned ISO")
    s.add_argument("--no-write", action="store_true", help="sony_a7ii: read the settings back only, write none")
    s.add_argument("--no-probe", action="store_true",
                   help="sony_a7ii: write only settings off the plan (no write-and-back of the others)")
    s = sub.add_parser("camera-settings", help="list every a7 II setting, whether the camera accepts it over USB "
                                               "and its allowed values (D-70a; no setting is written)")
    s.add_argument("backend")
    s.add_argument("--root", help="a folder under this PC's lab records folder (default: that folder; "
                                   "`kdic-acquire root show`)")
    s.add_argument("--session", default="s53")
    s.add_argument("--json", action="store_true")
    s = sub.add_parser("card-check", help="compare a record's images with the files on the camera's card, read in "
                                          "the PC's card reader (D-70b)")
    s.add_argument("record")
    s.add_argument("card", help="a folder on the card, for example D:/DCIM")
    s.add_argument("--root", help="a folder under this PC's lab records folder (default: that folder; "
                                   "`kdic-acquire root show`)")
    s.add_argument("--session", default="s53")
    s = sub.add_parser("root", help="show or set this PC's lab records folder (D-105b)")
    r = s.add_subparsers(dest="root_cmd", required=True)
    t = r.add_parser("show", help="print the lab records folder in effect and where it comes from")
    t.add_argument("--json", action="store_true")
    t = r.add_parser("set", help="set this PC's lab records folder (an existing absolute folder; kept in "
                                 "%%PROGRAMDATA%%\\K-DIC\\lab_records_root.txt)")
    t.add_argument("folder")
    s = sub.add_parser("exposure-check", help="glare and exposure of a captured image or a short test series: per "
                                              "colour channel the share at the white level, with one sentence of "
                                              "advice (X2-GLARE; reads files only)")
    s.add_argument("path", help="a camera file (ARW), a record folder or a folder of camera files")
    s.add_argument("--roi", help="the specimen's region x,y,width,height in analysis pixels (default: the record "
                                 "plan's exposure_region, else the whole frame)")
    s.add_argument("--json", action="store_true")
    return p
