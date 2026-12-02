# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""Words of the Acquire screens: the GUI's own refusals (rule, cause, fix, next step; FR-022), status words with a
symbol so that nothing is shown by colour alone, and the fixed labels. Qt-free."""
from __future__ import annotations

from kdic_gui.acquire.port import AcquireRefused, Refusal

MODES = ("training", "lab")
ROOT_BUTTON = "Set lab records folder"
# The console command beside the window's route; dropped (`route`) where this install has no kdic-acquire command.
OR_COMMAND = ", or with `kdic-acquire root set <folder>`"
MODE_NAMES = {"training": "Training (simulated camera and DAQ)", "lab": "Lab hardware"}
MODE_BANNERS = {
    None: "Choose Training or Lab hardware first.",
    "training": "TRAINING: simulated devices only; records go to the training folder, never into the lab records "
                "folder, marked simulated and exploratory.",
    "lab": "LAB HARDWARE: real devices only; records go to {root}, marked exploratory. This PC's lab records folder "
           f"is set on the Mode step with {ROOT_BUTTON}{OR_COMMAND} (D-105b).",
}
LAB_ROOT_UNKNOWN = "the lab's raw_data folder (named by the acquisition core, which this build lacks)"
# D-105b: a PC with no lab records folder set; the fix is the core's, naming the route of this install
LAB_NO_ROOT = "LAB HARDWARE: real devices only; no lab-hardware record can be written on this PC yet: {cause}. {fix}"
NO_DAQ = "traditional DIC: no DAQ time"
NO_ANALYSIS = "Analysis arrives with the Lab Release"
ANALYSE = "Analyse this record"
PREVIEW_BANNER = ("PREVIEW (live view): for aiming and focus only; it never becomes a measurement image, a record "
                  "file or an analysis input.")
DEV_FAKE = "FAKE ACQUISITION CORE (development only): no device is used and its records are not real data."
NO_CORE = ("NO ACQUISITION CORE in this build (kdic_acquire is missing): no camera or DAQ can be used here; the "
           "Analyse and Help tabs still work.")

GATE_WORDS = {"ok": "✓ ok", "mismatch": "✗ MISMATCH", "not_readable": "? not readable", "not_planned": "– not planned"}
CAP_WORDS = {"SUPPORTED": "✓ verified", "UNVERIFIED": "? UNVERIFIED", "UNSUPPORTED": "✗ unsupported",
             "SIMULATED": "~ simulated"}
IMAGE_WORDS = {"saved": "✓ safely saved", "lost": "✗ lost", "rejected": "✗ rejected (not a measurement image)",
               "changed": "✗ changed since it was recorded"}

# The GUI's own rules; the acquisition core's refusals (R-PLAN, R-QUAL, R-DISK, ...) are shown as the core gives them.
CATALOGUE: dict[str, tuple[str, str, str]] = {
    "R-MODE": ("acquisition starts with a mode: Training or Lab hardware (FR-005)",
               "Choose Training (simulated devices) or Lab hardware on the Mode step.",
               "Then choose the devices on the Devices step."),
    "R-TRAIN": ("training and lab records never mix (FR-006)",
                "In Training choose the simulated devices; for a real device switch to Lab hardware.",
                "Go to the Mode step and switch the mode, then choose the devices again."),
    "R-DRIVER": ("a device needs its driver on this PC (FR-010)",
                 "Install the driver named below (it is installed separately on each lab PC), or choose DAQ 'none'.",
                 "Restart K-DIC after the install; the device list then shows the device as ready."),
    "R-DEVICE": ("the chosen device must be connected and answering",
                 "Connect the device and switch it on; close any other program that uses it.",
                 "Choose the device again, then press Test each device."),
    "R-FORM": ("every planned setting and programme entry is entered in a form the app can read (FR-011)",
               "Correct the entry named in the cause.",
               "Press Check again."),
    "R-LIVEVIEW": ("live view is a preview and never becomes a measurement image (FR-012)",
                   "Take the measurement images with Acquire (RAW over USB); use live view only to aim and focus.",
                   "Go to the Run step and press Acquire after a clean check."),
    "R-OVERRIDE": ("only a failed block acceptance check (P10) may be overridden, by an explicit action (FR-021)",
                   "Fix the cause on the body or in the plan; the settings read-back, the per-file check, the "
                   "live-view exclusion and the Training / lab separation are never overridden.",
                   "Press Check again."),
    "R-CORE": ("acquisition needs the K-DIC acquisition core (kdic_acquire)",
               "Use a kdic-gui.exe build that includes the acquisition core.",
               "Open About to see what this build contains; the Analyse and Help tabs still work."),
    "R-BUSY": ("one acquisition at a time",
               "Wait for the running acquisition to end, or press Stop.",
               "Start the next run when the record view shows its result."),
    "R-COPY": ("a checked copy goes outside every record (the one it copies and any other), and a Training "
               "(simulated) record never goes under raw_data; a sealed record is never changed (FR-031, FR-006, D-44b)",
               "Choose a folder outside every record and outside raw_data, on the second disk.",
               "Press Copy to second disk again and choose that folder; the original record is unchanged."),
    "R-RECOVER": ("an interrupted record gets its recovery checksum list over the files present when it is opened; "
                  "it stays incomplete (FR-029, FR-030)",
                  "Make the record's folder writable for your user, or copy the record to a folder you can write "
                  "and open the copy.",
                  "Open the record again."),
    "R-HANDOFF": ("only a sealed record is sent to analysis from the Acquire tab",
                  "Open an incomplete record from the Analyse tab, which asks you to confirm and labels its results "
                  "'from an incomplete record'.",
                  "Start a new run for a sealed record."),
}


def route(text: str, backend) -> str:
    """`text` for this install: without the kdic-acquire console command (the frozen bundle; the core's
    `root_console`), the mention of that command beside the window's route is dropped (ROOTS round 3)."""
    return text if backend.root_console() else text.replace(OR_COMMAND, "")


def mode_banner(mode: str | None, backend) -> str:
    """The mode's banner; the Lab records folder is the acquisition core's (spec 001 FR-033), never the GUI's."""
    text = route(MODE_BANNERS[mode], backend)
    if mode != "lab":
        return text
    try:
        root = str(backend.records_root("lab"))
    except AcquireRefused as exc:
        r = exc.refusal
        if r.rule_id == "R-ROOT":  # the core names no lab folder on this PC (D-105b)
            return LAB_NO_ROOT.format(cause=r.cause.rstrip("."), fix=r.fix)
        root = LAB_ROOT_UNKNOWN
    except AttributeError:
        root = LAB_ROOT_UNKNOWN
    return text.format(root=root)


def refuse(rule_id: str, cause: str, *, fix: str | None = None, **details) -> AcquireRefused:
    """A refusal from the GUI's catalogue; `fix` replaces the catalogue's fix when the cause needs its own."""
    rule, default_fix, nxt = CATALOGUE[rule_id]
    return AcquireRefused(Refusal(rule_id, rule, cause, fix or default_fix, nxt, dict(details)))
