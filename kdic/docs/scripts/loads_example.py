"""The worked example of kdic/docs/LOADS.md: a SYNTHETIC pull with a known force law, written and read back.

Usage: python loads_example.py OUT_DIR   (OUT_DIR is new; nothing else is written)

Everything here is made up so that the answer is known: a machine table of the law F(t) = 300 (1 - exp(-t / 150)) N
with stroke 2 mm/min, sampled at 10 Hz and written in the documented generic format; 33 photos, one every 15 s, each
known to +- 0.44 s; the machine started 0.25 s before the operator's mark; a gauge whose axial strain rises by
0.0045 per photo with a lateral strain of -0.45 times that. It is not a measurement of any specimen. The script
prints the largest difference between the table's force and the law at the photo times (linear interpolation of a
10 Hz record of this law is within 1e-4 N).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import kdic
from kdic.post import loads as ld
from kdic.post.machine_record import read_machine_record
from kdic.post.photo_times import PhotoTime, PhotoTimes

OFFSET_S, PERIOD_S, HALF_S, N_PHOTOS = 0.25, 15.0, 0.44, 33
FIRST_S = 1.787        # the first photo since the mark: machine time 2.037 s, off the 10 Hz grid


def law(t: float) -> float:
    return 300.0 * (1.0 - math.exp(-t / 150.0))


def main(out: Path) -> None:
    out.mkdir(parents=True)
    table = out / "machine_synthetic.csv"
    rows = ["time (s),stroke (mm),force (N)"]
    rows += [f"{k / 10!r},{2.0 / 60.0 * k / 10!r},{law(k / 10)!r}" for k in range(4901)]
    table.write_text("\n".join(rows) + "\n", encoding="utf-8")
    stems = [f"img_{i:06d}" for i in range(N_PHOTOS)]
    photos = PhotoTimes(tuple(PhotoTime(i, s + ".tif", s, 1, "synthetic pull", FIRST_S + PERIOD_S * i, HALF_S,
                                        "synthetic") for i, s in enumerate(stems)),
                        "synthetic-example", {"kind": "operator_continue", "step_index": 1, "t_host_ns": 0},
                        "synthetic clock", {}, ())
    strain = ld.GaugeStrain(reference_stem=stems[0], stems=tuple(stems[1:]),
                            axial=tuple(0.0045 * i for i in range(1, N_PHOTOS)),
                            lateral=tuple(-0.45 * 0.0045 * i for i in range(1, N_PHOTOS)),
                            u_axial=(2e-4,) * (N_PHOTOS - 1), u_lateral=(2e-4,) * (N_PHOTOS - 1), measure="hencky",
                            method="CD", axis="y", gauge_id="rect-1", sigma_label="synthetic")
    result = ld.link_loads(photos, machine=read_machine_record(table),
                           link=ld.TimeLink(OFFSET_S, 0.3, "synthetic: known offset"),    # the figure's 0.3 s
                           section=ld.CrossSection(20.0, 2.0, "synthetic"), strain=strain)
    kdic.write_loads(result, out / "loads")
    worst = max(abs(row["force_n"] - law(row["machine_time_s"])) for row in result.rows)
    print(f"largest |force - law| at the photo times: {worst:.2e} N; folder {out / 'loads'}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
