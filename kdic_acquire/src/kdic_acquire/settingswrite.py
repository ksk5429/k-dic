"""The settings writes of a run, moved from run.py (KR-155, at most 400 lines per module; a pure move): the plan's
camera_writes before the gate reads the settings back (FR-013a, D-70a), and an error after them that names what
K-DIC wrote on the body (AS-05, G5). ``SettingsWrites`` is that part of ``run.Acquisition``, which inherits it.
"""
from __future__ import annotations

import contextlib
from typing import Iterator

from .refusal import Refusal, refuse


class SettingsWrites:
    def _write_settings(self) -> tuple[dict, ...]:
        """FR-013a (D-70a): the plan's camera_writes, before the gate reads the settings back. The camera refuses
        (R-WRITE) on a declined, refused or differing write, so the run stops before its first image and record."""
        names = self.plan.camera_writes
        if not names:
            return ()
        if not hasattr(self.camera, "write_settings"):
            raise refuse("R-CAP", f"{self.camera.identity.model} cannot write settings over the cable; set "
                                  f"{', '.join(names)} on the body and remove camera_writes from the plan")
        rows: list[dict] = []  # each row as the camera makes it: a write cut short by an error is kept (r2, W2)
        with self._naming_writes():  # G5 residual: a later write's error names the writes before it
            try:
                self.camera.write_settings(self.plan.camera_settings, names, rows_out=rows)
            finally:  # the rows of a refused or an interrupted write are writes of this run too
                written = tuple(dict(r, check=self._n_checks) for r in rows)
                self._writes += written
                if written:
                    self.journal.add("settings_written", writes=list(written))
        return written

    def _done_writes(self) -> list[dict]:
        """This check's settings writes that reached the body, without their descriptors (AS-05)."""
        return [{k: v for k, v in w.items() if k != "descriptor"} for w in self._writes
                if w.get("check") == self._n_checks and w.get("status") == "written"]

    @contextlib.contextmanager
    def _naming_writes(self) -> Iterator[None]:
        """An error after this check's settings writes says what K-DIC wrote on the body (AS-05): a refusal in its
        cause, any other error (a device lost, G5) in a note, which the CLI prints under its DEVICE LOST line."""
        try:
            yield
        except Exception as exc:
            done = self._done_writes()
            if not done:
                raise
            what = f"K-DIC wrote {', '.join(w['setting'] for w in done)} on the camera before this"
            if isinstance(exc, Refusal):
                raise Refusal(exc.rule_id, f"{exc.cause}; {what} refusal (each read back as planned)", exc.fix,
                              exc.next, dict(exc.details, settings_written=done)) from None
            exc.add_note(f"{what} error (each read back as planned)")
            raise

    @property
    def settings_written(self) -> tuple[dict, ...]:
        """Every settings write of this run, each row with the check it came from (``check``: 1, 2, ...). A later
        check finds a setting already written "unchanged", so the image notes carry them all (review r1, G1)."""
        return tuple(self._writes)
