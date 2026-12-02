"""The end of a run, moved from run.py (KR-155, at most 400 lines per module; a pure move): stop the DAQ session,
close the streams, write run_end and the README, then seal the record or mark it incomplete (FR-020, FR-030,
D-68a). ``RunEnd`` is that part of ``run.Acquisition``, which inherits it; ``RunResult`` is what a run returns.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from . import clock as ck
from . import exposure
from . import recordtexts as texts
from .record import RUN_END, SealError


@dataclass(frozen=True)
class RunResult:
    state: str  # sealed | incomplete
    path: Path
    n_saved: int
    reason: str | None = None
    refusal: dict | None = None
    checksums_ok: bool = False
    n_files: int = 0
    stop: dict | None = None  # the operator's Stop in four texts (R-STOP), sealed or not; None when nobody stopped
    steps_completed: tuple[dict, ...] = ()
    steps_not_taken: tuple[dict, ...] = ()


def _daq_fault(summary: dict) -> str | None:
    """The device error in a DaqSession.stop summary, or None. Every entry in ``errors`` comes from a driver error,
    a failed closing marker or a failed final read (daqsession.py: "the run is then not clean")."""
    if summary.get("timer_error"):
        return f"device stopped answering: {summary['timer_error']}"
    if summary.get("stop_error"):
        return f"DAQ stop failed: {summary['stop_error']}"
    if summary.get("errors"):
        return "DAQ error at the end of the run: " + "; ".join(str(e) for e in summary["errors"])
    return None


class RunEnd:
    """The end of ``run.Acquisition``: its record writer, DAQ session, images and steps are set by
    ``Acquisition._acquire``."""

    def _steps(self) -> tuple[list[dict], list[dict]]:
        """The steps completed and the planned steps not taken (cut short or not started), for run_end and README."""
        saved: dict[int, int] = {}
        for i in self.images:
            if i["status"] == "saved":
                saved[i["step_index"]] = saved.get(i["step_index"], 0) + 1
        done, steps = set(self._steps_done), self.plan.programme.steps
        completed = [{"step_index": k, "label": s.label, "n_images": s.n_images,
                      **self.dropouts.step_counts(s.n_images, saved.get(k, 0))}  # X5-DROP: photos missed in a gap
                     for k, s in enumerate(steps) if k in done]
        not_taken = [{"step_index": k, "label": s.label, "n_images_planned": s.n_images,
                      "n_images_saved": saved.get(k, 0),
                      "status": "cut short" if k in self._steps_started else "not started"}
                     for k, s in enumerate(steps) if k not in done]
        return completed, not_taken

    def _image_rows(self, not_taken: list[dict], end_reason: str) -> list[dict]:
        """run_end's image rows; each image of a step cut short carries its own note (FR-020, FR-030)."""
        cut = {s["step_index"]: s for s in not_taken if s["status"] == "cut short"}
        rows = []
        for r in self.images:
            s = cut.get(r["step_index"])
            rows.append(r if s is None else dict(r, note=(
                f"step '{s['label']}' was cut short ({s['n_images_saved']} of {s['n_images_planned']} images saved): "
                f"{end_reason}; this image is kept as it was written, and the step is listed as not taken")))
        return rows

    # ---- end -----------------------------------------------------------------------------------------------
    def _stop_daq(self, clean: bool, reason: str | None) -> tuple[bool, str | None, dict | None]:
        """Stop the DAQ session. A device error found here (a timer error, a failed stop, a driver error, a failed
        closing marker or final read) makes the end forced, never clean, and the end reason names it (FR-020, D-68a);
        a clean end's own reason ("stopped by the operator") is kept after it."""
        if self.session is None:
            return clean, reason, None
        try:
            summary = self.session.stop(clean=clean)
        except Exception as exc:
            summary = {"stop_error": f"{type(exc).__name__}: {exc}"}
        fault = _daq_fault(summary)
        if fault is not None and (clean or reason is None):
            clean, reason = False, fault if reason is None else f"{fault} (after: {reason})"
        return clean, reason, summary

    def _close_streams(self) -> None:
        """Close the frame times and write the simulation truth, if any, before run_end."""
        if hasattr(self, "frames") and not self.frames.closed:
            self.frames.close()
        truth = {k: d.simulation_truth() for k, d in (("camera", self.camera), ("daq", self.daq))
                 if d is not None and hasattr(d, "simulation_truth")}
        if truth and not self.w.closed:
            self.w.write_json("simulation/truth.json", dict(truth, note="simulation truth; never an analysis input"))

    def _run_end_doc(self, clean: bool, end_reason: str, n_saved: int, summary: dict | None, refusal: dict | None,
                     stop: dict | None, completed: list[dict], not_taken: list[dict]) -> dict:
        return {"format": "kdic run_end 1", "run_id": self.run_id, "clean": clean, "end_reason": end_reason,
                "t_end": {"host_utc_ns": self.clock.utc_ns(), "host_mono_ns": self.clock.now_ns()},
                "counters": {"images_planned": self.plan.programme.n_images, "images_saved": n_saved,
                             "steps_planned": len(self.plan.programme.steps), "steps_completed": len(completed),
                             "daq": summary}, "last_item": self.images[-1]["frame_index"] if self.images else None,
                "steps_completed": completed, "steps_not_taken": not_taken,
                "images": self._image_rows(not_taken, end_reason), "refusal": refusal, "stop": stop,
                "exposure_check": exposure.summary([(r["file_name"], r["exposure"]) for r in self.images
                                                    if r["status"] == "saved" and "exposure" in r]),
                **self.timed.run_end(self.images),  # X4-CONT: the start mark, late photos, the stated speed
                **self.dropouts.run_end(self.camera),  # X5-DROP: each camera drop-out and the photos it cost
                "host_clock_end": ck.host_clock_record(self.clock, role="acquisition")}

    def _end(self, clean: bool, reason: str | None, refusal: dict | None, stop: dict | None = None) -> RunResult:
        w = self.w
        clean, reason, summary = self._stop_daq(clean, reason)
        n_saved = sum(1 for i in self.images if i["status"] == "saved")
        completed, not_taken = self._steps()
        try:
            self._close_streams()
            end = self._run_end_doc(clean, reason or "programme completed", n_saved, summary, refusal, stop,
                                    completed, not_taken)
            self.journal.add("end", clean=clean, reason=reason or "programme completed")
            self.journal.close()
            w.write_json(RUN_END, end)
        except OSError as exc:  # AS-08 (a full disk): the record is marked incomplete below, never left open
            clean = False
            reason = (f"the end of the run could not be written ({type(exc).__name__}: {exc})"
                      + (f" (after: {reason})" if reason else ""))
        end_reason = reason or "programme completed"
        steps = {"stopped": stop is not None, "steps_completed": completed, "steps_not_taken": not_taken,
                 **self.dropouts.ended()}

        def readme(state: str, why: str | None) -> str:
            devices = getattr(self, "devices", None) or texts.devices_doc(self.camera, self.daq, ())
            return texts.readme(folder=self.run_id, plan=self.plan, state=state, reason=why, devices=devices,
                                n_saved=n_saved, data_origin=self.report.data_origin,
                                created_local=self._when.isoformat(timespec="seconds"), labels=self._labels(),
                                steps_completed=completed, steps_not_taken=not_taken, tie=self.report.tie_outputs,
                                timed=self.timed.summary(self.images),
                                extra=self.dropouts.readme_lines(self.camera, n_saved),
                                sensors=(summary or {}).get("sensor_log"))

        if clean:
            try:
                sealed = w.seal(readme("sealed", reason))
                self.state = "sealed"
                if stop is not None:
                    self.emit("stopped", outcome="sealed", **stop)
                self.emit("sealed", path=str(w.path), n_files=sealed.n_files, checksums_ok=True,
                          end_reason=end_reason, **steps)
                return RunResult("sealed", w.path, n_saved, reason, None, True, sealed.n_files, stop,
                                 tuple(completed), tuple(not_taken))
            except (SealError, OSError) as exc:  # CW1: a file held by another program refuses the seal, never run()
                reason = f"seal refused: {type(exc).__name__}: {exc}" if isinstance(exc, OSError) else \
                    f"seal refused: {exc}"
        try:
            w.mark_incomplete(reason or "not clean", readme("incomplete", reason))
        except OSError as exc:  # AS-08: the lock is freed all the same; recovery writes the mark when it can
            reason = (f"{reason or 'not clean'}; the incomplete mark could not be written either "
                      f"({type(exc).__name__}: {exc}); run 'kdic-acquire recover' on this record")
        if w.list_error:
            reason = f"{reason or 'not clean'}; {w.list_error}"
        self.state = "incomplete"
        if stop is not None:
            self.emit("stopped", outcome="incomplete", **stop)
        self.emit("incomplete", path=str(w.path), reason=reason, end_reason=end_reason, **steps)
        return RunResult("incomplete", w.path, n_saved, reason, refusal, False, 0, stop, tuple(completed),
                         tuple(not_taken))
