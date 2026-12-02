"""Refusals: every blocked action states its rule, the cause, the fix and the next step, in words (FR-022, KR-315).

The rule ids follow DESIGN_UX section 1.7 and ACQ_WORKER_v1 (CONTRACTS_V2 section 9); the GUI shows the four texts of
``Refusal.to_dict()`` for every refusal, so no meaning is carried by colour alone.
"""
from __future__ import annotations

from dataclasses import dataclass

from .rootroute import for_this_install


@dataclass(frozen=True)
class Rule:
    title: str
    fix: str
    next: str


CATALOGUE: dict[str, Rule] = {
    "R-TRAIN": Rule("training and lab records never mix",
                    "Use Training mode with simulated devices (records go to the training folder), or Lab hardware "
                    "mode with real devices (records go to this PC's lab records folder).",
                    "Switch the mode on the first screen, or choose the matching devices, then check again."),
    "R-ROOT": Rule("the records folder must be safe and permanent",
                   "Choose a records folder on a local data disk, not inside the K-DIC install folder, a temporary "
                   "folder or a cloud-synced folder. Lab-hardware records go only under this PC's lab records "
                   "folder (`kdic-acquire root show` prints it; F:\\RESEARCH\\raw_data on the lab PC), set once "
                   "per PC with `kdic-acquire root set <absolute folder>` (D-105b, FR-033); until then, use "
                   "Training.",
                   "Correct the records folder (or set this PC's lab records folder), then check again."),
    "R-DISK": Rule("the run must fit on the disk before it starts",
                   "Free disk space on the records drive, or plan fewer images.",
                   "Check again; the cost table shows the space the plan needs."),
    "R-PLAN": Rule("the camera must match the plan before every image",
                   "Set the camera body to the planned value, or let the plan write it over USB where the camera "
                   "accepts it (camera_writes, D-70a), or change the plan.",
                   "Press Check again; the read-back table must show every row as ok."),
    "R-FORM": Rule("every entry of a run plan or a command is in a form K-DIC can read (FR-011)",
                   "Correct the entry named in the cause; `kdic-acquire plan-template` prints a plan to start from.",
                   "Run the command again with the corrected entry."),
    "R-QUAL": Rule("only uncompressed full-sensor RAW images are measurement images",
                   "On the body set Quality to RAW (no JPEG) and RAW File Type to Uncompressed; use Single Shooting "
                   "(continuous drive drops RAW to 12 bits).",
                   "Take a probe image; the per-file check must pass before the series starts."),
    "R-WRITE": Rule("a setting the plan writes must be settable, allowed, accepted and read back equal (FR-013a)",
                    "Set it on the body by hand and remove it from the plan's camera_writes, or plan a value the "
                    "camera lists as allowed; `kdic-acquire camera-settings` lists what the camera accepts over USB.",
                    "Check again; the run starts only when every written setting reads back as planned."),
    "R-DISPLAY": Rule("a target shown on a monitor is photographed only while the screen shows it pixel for pixel",
                      "Keep the monitor at its panel's native mode with HDR, night light and calibration curves off, "
                      "silence notifications (Windows: Do not disturb) and keep other windows off that monitor; then "
                      "run the dry mode until every screen check is equal.",
                      "Start a new series; the record of this one stays as it is."),
    "R-ISO": Rule("the ISO must match the plan",
                  "Set the ISO on the body to the planned value, or change the plan.",
                  "Press Check again."),
    "R-ASPECT": Rule("the full sensor (3:2) is used",
                     "On the body set Aspect Ratio to 3:2.",
                     "Press Check again."),
    "R-CHECKLIST": Rule("settings the cable cannot read are confirmed by the operator",
                        "Set each listed item on the body (menu path shown) and tick it.",
                        "Tick every item, then press Check again; the first image proves them."),
    "R-CAP": Rule("a run uses only what its devices can do",
                  "Choose a device whose capability card lists the ability, or remove it from the plan.",
                  "Open Devices and read the capability card."),
    "R-DRIVER": Rule("the NI USB-6212 needs the NI-DAQmx driver",
                     "Install NI-DAQmx from https://www.ni.com/en/support/downloads/drivers/download.ni-daq-mx.html "
                     "(it is installed separately on each lab PC), or choose DAQ 'none'.",
                     "Restart K-DIC after the install; the device list then shows the 6212."),
    "R-DEVICE": Rule("the chosen device must be connected and answering",
                     "Connect the device (for the 6212 use the new USB cable, not the old one), close any other "
                     "program that uses it, then test the device.",
                     "Press Test each device; the run stays stopped until it answers."),
    "R-LOCK": Rule("one program uses a device at a time",
                   "Close the other program that holds the device (for example Imaging Edge or NI MAX test panels).",
                   "Press Test each device again."),
    "R-OUTPUT": Rule("no output is driven on real lab hardware without the author's approval",
                     "Run with outputs off (the clock tie is then 'not provided'). An approval is never a plan or "
                     "device option: after the author decides, the lead enables it in the build "
                     "(kdic_acquire.approvals).",
                     "Ask the lead; outputs on simulated devices are always allowed."),
    "R-OVERRIDE": Rule("only a failed block acceptance check (P10) may be overridden (FR-021)",
                       "Remove the override from the plan and fix the cause on the body or in the plan; the settings "
                       "read-back, the per-file check, the live-view exclusion and the Training/lab separation are "
                       "never overridden.",
                       "Edit the plan, then check again."),
    "R-TIE": Rule("one DO line and one AI channel are reserved for the clock tie in every DAQ run (D-59c)",
                  "Move the sensor to another AI channel; the tie channel carries only the DO copy.",
                  "Edit the DAQ channels, then check again."),
    "R-RATE": Rule("the NI USB-6212 has 8 differential inputs and 400 kS/s in total",
                   "Use at most 8 AI channels (the tie channel included) and a rate whose total stays within "
                   "400 kS/s; 10 kS/s per channel is the default.",
                   "Edit the DAQ plan, then check again."),
    "R-POWER": Rule("the camera needs enough power for the run",
                    "Charge the battery or use the mains adapter (the lab owns a Sony AC-PW20).",
                    "Press Check again; the cost table shows the power state."),
    "R-STATE": Rule("the run follows plan, check, acquire, seal",
                    "Run the steps in order; a finished run is never restarted.",
                    "Start a new run for new images."),
    "R-STOP": Rule("a Stop ends the run; after at least one full step the record is sealed (D-68a)",
                   "Nothing to fix: the images taken are kept. After at least one full step of the plan the record "
                   "is sealed as 'stopped by the operator' and lists the planned steps not taken; a Stop before the "
                   "first full step leaves the record marked incomplete.",
                   "Start a new run for the steps not taken; the stopped record stays as it is."),
}


# R-OUTPUT for a camera (review R2, CW3): a release is the camera's output, and it has no "outputs off" mode.
CAMERA_OUTPUT_FIX = ("A camera release on the real body is an output and waits for the author's go-ahead (the SA2 "
                     "bring-up); until then K-DIC only reads the body (Check), and images come from Training with the "
                     "simulated camera. An approval is never a plan or device option: after the author decides, the "
                     "lead enables it in the build (kdic_acquire.approvals).")
# The camera's own texts (bench 2026-10-26): R-DEVICE's catalogue fix names the 6212's cable, and Windows Photos
# held the a7 II's WPD session until Windows reported it hung (HRESULT 0x802A0006, E_WPD_DEVICE_IS_HUNG).
CAMERA_CONNECT_FIX = ("Switch the camera on (if it switched itself off, its Power Save Start Time ran out: wake it, "
                      "and set MENU > Setup > Power Save Start Time longer, for example 30 min), set MENU > Setup > "
                      "USB Connection to PC Remote, connect it straight to "
                      "this PC with a USB data cable (not a charge-only cable or a hub), and close Windows Photos and "
                      "any other program that uses the camera, such as Imaging Edge; then test the camera again.")
CAMERA_HUNG_FIX = ("Close Windows Photos (end its background process too, in Task Manager) and any other program that "
                   "uses the camera, such as Imaging Edge; then switch the camera off and on and test it again.")
CAMERA_MEMORY_FIX = ("Wait a few seconds for the camera to hand over the image it holds; if its memory stays full, "
                     "switch the camera off and on, then check again.")
CAMERA_CONTROL_LOST = ("the USB link was lost, so K-DIC could not send PriorityMode 0xD25A = 0 (libgphoto2's 'Camera' "
                       "value): the camera's buttons may not respond until you switch the camera off and on")


class Refusal(Exception):
    """A refused action. ``to_dict()`` gives the four texts the GUI shows."""

    def __init__(self, rule_id: str, cause: str, fix: str, next_step: str, details: dict | None = None) -> None:
        super().__init__(f"{rule_id}: {cause} Fix: {fix} Next: {next_step}")
        self.rule_id, self.cause, self.fix, self.next = rule_id, cause, fix, next_step
        self.details = dict(details or {})

    def to_dict(self) -> dict:
        return {"rule_id": self.rule_id, "cause": self.cause, "fix": self.fix, "next": self.next,
                "details": self.details}


def refuse(rule_id: str, cause: str, details: dict | None = None, *, fix: str | None = None,
           next_step: str | None = None) -> Refusal:
    """Build a refusal from the catalogue; ``cause`` says what was found, in words. ``fix`` and ``next_step`` replace
    the rule's texts where the rule covers causes that are fixed differently (R-OUTPUT for a camera, the R-TIE
    causes other than a sensor on the tie channel). A text naming `kdic-acquire root set` or `root show` names the
    window's route instead on an install without that console command (``rootroute``)."""
    rule = CATALOGUE[rule_id]
    if not cause or not cause.strip():
        raise ValueError(f"refusal {rule_id} needs a cause")
    texts = (cause.strip(), fix or rule.fix, next_step or rule.next)
    return Refusal(rule_id, *(for_this_install(t) for t in texts), details)
