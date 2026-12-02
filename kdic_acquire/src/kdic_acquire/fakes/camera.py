"""The fake camera for Training mode and tests: synthetic speckle TIFFs with a known imposed displacement per step,
a body whose settings are read back like the a7 II's, and the faults the run must handle (a setting changed on the
body, the cable pulled, a compressed file). Every ability is SIMULATED; it never writes a physical record.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .. import __version__
from ..clock import HostClock
from ..devices import (Availability, BackendInfo, Capability, Capture, ChecklistItem, DeviceIdentity, DeviceLost,
                       FileCheck, LiveFrame, Reading, Status)
from . import speckle, tiff

BACKEND_ID = "fake_camera"
MODEL = "K-DIC simulated speckle camera"
DEFAULT_BODY = {"quality": "RAW", "drive": "single", "aspect": "3:2", "focus_mode": "MF", "shutter_s": 0.8,
                "f_number": 8.0, "iso": 100}
CHECKLIST = (ChecklistItem("raw_type", "RAW File Type: Uncompressed (simulated: the cable cannot read it)",
                           "MENU > Camera Settings 1 > RAW File Type"),)
CONVENTION = ("u along columns (x, to the right), v along rows (y, down), in pixels; a material point at (x, y) in "
              "the reference image (frame 0) is at (x + u, y + v) in this image")


class FakeCamera:
    def __init__(self, clock: HostClock, *, width: int = 640, height: int = 480, seed: int = 1,
                 radius_px: float = 2.5, noise_dn: float = 40.0, capture_s: float = 0.2,
                 shift_per_step_px: tuple[float, float] = (0.5, 0.25), body: dict | None = None,
                 change_setting_at: dict | None = None, fail_at: int | None = None, fault: str | None = None,
                 serial: str = "SIM-CAM-0001", checklist: bool = True) -> None:
        self.clock = clock
        self.width, self.height, self.seed = int(width), int(height), int(seed)
        self.noise_dn, self.capture_s = float(noise_dn), float(capture_s)
        self.shift = (float(shift_per_step_px[0]), float(shift_per_step_px[1]))
        self.body = dict(DEFAULT_BODY if body is None else body)
        self.change_at = dict(change_setting_at or {})
        self.fail_at, self.fault, self._checklist = fail_at, fault, checklist
        self.pattern = speckle.make_pattern(self.width, self.height, seed=self.seed, radius_px=radius_px)
        self.identity = DeviceIdentity("camera", BACKEND_ID, MODEL, serial, firmware=f"sim {__version__}",
                                       driver="none (simulated)", simulated=True,
                                       token="sim-camera")
        self._step = (0, "reference")
        self._counter = 0
        self._frames: list[dict] = []

    # ---- protocol ------------------------------------------------------------------------------------------
    def capabilities(self) -> tuple[Capability, ...]:
        note = "simulated device: no hardware ability is claimed"
        names = ("settings_readback", "capture:still_tiff16", "live_view", "time_stamp:command_issued",
                 "time_stamp:transfer_end", "per_file_check")
        return tuple(Capability(n, Status.SIMULATED, note=note) for n in names)

    def checklist(self) -> tuple[ChecklistItem, ...]:
        return CHECKLIST if self._checklist else ()

    def release_permitted(self) -> tuple[bool, str]:
        return True, "simulated device"

    def read_settings(self) -> dict[str, Reading]:
        return {k: Reading(v, "device_property", f"SIM {k}") for k, v in self.body.items()}

    def on_step(self, step_index: int, label: str) -> None:
        self._step = (int(step_index), str(label))

    def displacement(self, step_index: int) -> tuple[float, float]:
        return self.shift[0] * step_index, self.shift[1] * step_index

    def capture(self, frame_index: int) -> Capture:
        self.clock.sleep_ns(int(self.capture_s * 1e9))
        if self.fail_at is not None and frame_index >= self.fail_at:
            raise DeviceLost(f"{MODEL}: simulated cable pull at frame {frame_index}")
        step, label = self._step
        u, v = self.displacement(step)
        img = speckle.render(self.pattern, u, v, self.width, self.height)
        rng = np.random.default_rng([self.seed, frame_index])
        data = tiff.encode_uint16(speckle.to_uint16(img, noise_sd=self.noise_dn, rng=rng),
                                  compression=8 if self.fault == "compressed" else 1)
        self._counter += 1
        self._frames.append({"frame_index": int(frame_index), "step_index": step, "step_label": label,
                             "u_px": u, "v_px": v, "camera_counter": self._counter})
        for idx, (key, value) in self.change_at.items():
            if self._counter == idx:
                self.body[key] = value
        return Capture(data, f"SIM{self._counter:05d}.TIF", ".tif", "image/tiff", self.width, self.height,
                       camera_counter=self._counter, meta={"imposed_displacement_px": [u, v]})

    def check_file(self, data: bytes) -> FileCheck:
        try:
            head = tiff.read_header(data)
        except ValueError as exc:
            return FileCheck(False, "R-QUAL", f"not a readable TIFF: {exc}")
        details = dict(head)
        if head.get("compression") != 1:
            return FileCheck(False, "R-QUAL", f"the file is compressed (TIFF compression {head.get('compression')})",
                             details)
        if head.get("bits_per_sample") != 16 or head.get("samples_per_pixel") != 1:
            return FileCheck(False, "R-QUAL", "the file is not 16-bit grayscale", details)
        if (head.get("width"), head.get("height")) != (self.width, self.height):
            return FileCheck(False, "R-QUAL", "the file is not the full sensor", details)
        return FileCheck(True, None, None, details)

    def live_frame(self) -> LiveFrame:
        u, v = self.displacement(self._step[0])
        img = speckle.render(self.pattern, u, v, self.width, self.height)
        step = max(1, self.height // 360)
        return LiveFrame((img[::step, ::step] * 255).astype(np.uint8), self.clock.now_ns())

    def cycle_s(self) -> tuple[float, str]:
        return self.capture_s, "simulated cycle"

    def bytes_per_image(self) -> int:
        return self.width * self.height * 2 + 200

    def simulation_truth(self) -> dict:
        return {"kind": "rigid_translation", "convention": CONVENTION, "pattern": self.pattern.describe(),
                "image": {"width_px": self.width, "height_px": self.height, "noise_sd_dn": self.noise_dn,
                          "background": speckle.DEFAULT_BACKGROUND, "contrast": speckle.DEFAULT_CONTRAST},
                "shift_per_step_px": list(self.shift), "frames": list(self._frames)}

    def close(self) -> None:
        pass


def _open(clock: HostClock, **options: Any) -> FakeCamera:
    return FakeCamera(clock, **options)


def backend_info() -> BackendInfo:
    return BackendInfo(BACKEND_ID, "camera", MODEL, "Simulated camera (Training)", True,
                       probe=lambda: Availability("ready", "simulated camera, always available"), open=_open,
                       discover=lambda: [{"device": "sim0", "model": MODEL}], version=__version__)
