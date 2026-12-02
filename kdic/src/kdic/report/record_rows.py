"""Two parts of the text report of a run that come from the run's own files (lead ruling 61 (b); D-106).

- Each image's valid-point fraction, with a warning naming every image without a valid point, so that a run is
  never reported as only "complete" over empty frames.
- GPG Table 6.1's H1 (camera), H2 (image size) and H9 (exposure time) from the sealed record the run was made from,
  when the run folder has no hardware.json: the "hardware" block of run_info.json's record (the window fills it from
  the record's manifest, devices.json, frame notes and settings gate). Every other row stays "not provided"
  (KR-200: never guessed); a record that is not sealed gives none.

Provenance: written by INT-R4 from spec 002 FR-008, FR-019 and KR-200 (specification level); no third-party code.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from kdic.hardware import HardwareRecord

RECORD_ROWS = ("camera", "image_size", "exposure_time")       # H1, H2, H9


def hardware_from_record(record: dict | None) -> HardwareRecord:
    """H1, H2 and H9 from a sealed record's "hardware" block; the empty record for anything else."""
    if not record or record.get("state") != "sealed" or not record.get("hardware"):
        return HardwareRecord()
    block = dict(record["hardware"])
    unknown = sorted(set(block) - set(RECORD_ROWS))
    if unknown:
        raise ValueError(f"run_info.json's record names hardware rows {unknown}; a record gives only "
                         f"{list(RECORD_ROWS)} (H1, H2, H9)")
    return HardwareRecord(**block)


def _marked(valid_row, flags_row) -> str:
    """'; of which marked M (NAME m, ...), unmarked U' of one image (T8-FLAGS item 3, the red team's B3): the valid
    points that carry a warning mark of the register (`kdic.flag_words`), by mark, and the rest."""
    import kdic.flag_words as flag_words  # noqa: PLC0415  (by full name: kdic.__getattr__ would load kdic.api)
    m = int(flag_words.marked(flags_row, valid_row).sum())
    by = flag_words.mark_counts(flags_row, valid_row)[0]
    named = f" ({', '.join(f'{k} {v}' for k, v in by.items())})" if by else ""
    return f"; of which marked {m}{named}, unmarked {int(np.asarray(valid_row).sum()) - m}"


def valid_points_section(valid, names: Sequence[str], flags=None) -> str:
    """'## Valid points per image': one line per analysed image (n of N, %; with `flags`, the marked and unmarked
    valid points of it), then the warning when one has none. 'valid' keeps KR-024's rule."""
    valid = np.asarray(valid, dtype=bool)
    n = valid.shape[1] if valid.ndim == 2 else 0
    lines, empty = ["## Valid points per image", ""], []
    for i, (name, row) in enumerate(zip(names, valid)):
        k = int(row.sum())
        lines.append(f"- {name}: {100.0 * k / n if n else 0.0:.1f} % ({k} of {n})"
                     + ("" if flags is None else _marked(row, np.asarray(flags)[i])))
        if k == 0:
            empty.append(name)
    if empty:
        verb = "has" if len(empty) == 1 else "have"
        lines += ["", f"Warning: {len(empty)} of {len(valid)} images {verb} no valid point: {', '.join(empty)}. "
                      "The run is complete, but these images carry no result."]
    return "\n".join(lines) + "\n"


def run_valid_points(npz_path: Path) -> str | None:
    """The section for a run's result file (None when the folder has none, or the file holds no `valid` array);
    images are named from its `images` and `frame_index` arrays, else by their number."""
    if not npz_path.is_file():
        return None
    with np.load(npz_path, allow_pickle=False) as z:
        if "valid" not in z.files:
            return None
        valid = np.asarray(z["valid"])
        flags = np.asarray(z["flags"]) if "flags" in z.files else None          # T8-FLAGS item 3
        if "images" in z.files and "frame_index" in z.files:
            images = [str(p) for p in z["images"]]
            names = [Path(images[int(i)].replace("\\", "/")).name for i in np.asarray(z["frame_index"])]
        else:
            names = [f"image {k + 1}" for k in range(valid.shape[0])]
        return valid_points_section(valid, names, flags)
