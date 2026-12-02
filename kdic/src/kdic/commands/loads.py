"""`k-dic loads RECORD [--machine FILE ...] [--speed-mm-per-min V] [--width-mm W --thickness-mm T --section-source
TEXT] [--run RUN --gauges DIR [--gauge ID] [--axis x|y]] --out DIR`: force with every photo and a stress-strain
table (X3-LOADS; D-167f X3).

Provenance: written by the X3-LOADS builder (TRAIN8 extras, 11 Nov 2026) from the unit's brief; the folder helpers
are `k-dic gauges`'s (one owner); no third-party code. The user's guide is kdic/docs/LOADS.md.

Inputs: RECORD, the folder of a kdic_acquire record (its frame_times.csv, journal.jsonl and photo sidecars are
read; nothing in it is written); the testing machine's exported table (`post.machine_record`: columns and units as
the user names them or as its header states them); or, without one, the constant speed of the pull; the
cross-section as typed by the user, with its source; and, for strain, a complete run folder of `k-dic analyse` on
photos of RECORD with the `k-dic gauges` folder of that run. Output: a new folder with loads.csv (one row per
photo), loads.json (kdic-loads/1: every column's unit and source, and every input), loads.png and loads.pdf (when
matplotlib is installed) and manifest.json (written last); refused when it exists and is not empty, or lies in a
run folder or in an acquisition record. Exit codes: 0 done, 1 failed, 3 refused (cause, fix and next step on
stderr). `loads_table`, `gauge_strain` and `write_loads` are the functions the window's Results tab calls.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from kdic.commands import gauges as gcmd
from kdic.commands.gauges import Refused
from kdic.post import loads as ld
from kdic.post import loads_out
from kdic.post.machine_record import QUANTITIES, MachineRecord, MachineRecordError, read_machine_record
from kdic.post.photo_times import FRAME_TIMES, JOURNAL, PhotoTimesError, read_photo_times

COMMAND = "loads"
API = ("loads_table", "gauge_strain", "write_loads")
HELP = "force, stroke, nominal stress and gauge strain at every photo of an acquisition record (X3)"
EXIT_FAILED, EXIT_REFUSED = 1, 3
GAUGES_FILE, GAUGES_SCHEMA = "gauges.json", "kdic-gauges/1"
ON_COMMAND_LINE = "stated by the user on the command line"

__all__ = ["COMMAND", "API", "HELP", "add_parser", "run", "loads_table", "gauge_strain", "write_loads"]


# ------------------------------------------------------------------ strain of a K-DIC run's gauge
def _stem(path: str) -> str:
    return re.split(r"[\\/]", str(path))[-1].rsplit(".", 1)[0]


def gauge_strain(run, gauges, *, gauge: str | None = None, axis: str = "y") -> ld.GaugeStrain:
    """The mean axial and lateral strain per frame of one area gauge of the `k-dic gauges` folder `gauges` of the
    run folder `run`; `axis` is the image axis of the pull ('y': axial eyy, lateral exx; 'x': the reverse)."""
    from kdic.io.runstore import sha256_file  # noqa: PLC0415
    if axis not in ld.AXIAL:
        raise Refused(f"--axis: the axis of the pull is x or y (image axes), got {axis!r}", fix="give --axis x or y")
    arrays = gcmd.load(gcmd.record(run, gcmd.PRIMARY, "run folder"))
    doc = json.loads(gcmd.record(gauges, GAUGES_FILE, "gauges folder").read_text(encoding="utf-8"))
    if doc.get("schema") != GAUGES_SCHEMA or doc["run"]["manifest_sha256"] != sha256_file(Path(run) / gcmd.MANIFEST):
        raise Refused(f"gauges folder: {gauges} was not computed from the run {run}",
                      fix="give the k-dic gauges folder of this run")
    ids = [g["id"] for g in doc["gauges"]]
    areas = [g for g in doc["gauges"] if g["kind"] != "extensometer"]
    if gauge is None:
        if len(areas) != 1:
            raise Refused(f"gauge: the gauges folder holds {len(areas)} area gauges ({', '.join(ids)})",
                          fix="name the gauge to read with --gauge")
        chosen = areas[0]
    else:
        chosen = next((g for g in doc["gauges"] if g["id"] == gauge), None)
        if chosen is None:
            raise Refused(f"gauge: the gauges folder holds no gauge {gauge!r} (it holds: {', '.join(ids)})",
                          fix="name one of these with --gauge")
        if chosen["kind"] == "extensometer":
            raise Refused(f"gauge: {gauge} is an extensometer, which has no axial and lateral strain",
                          fix="name an area gauge (a rectangle, a polygon or a grid cell) with --gauge")
    if chosen["values"] is None:
        raise Refused(f"gauge: {chosen['id']} holds no value ({chosen.get('reason')})",
                      fix="give a gauge that holds valid points")
    images = [_stem(q) for q in arrays["images"].tolist()]
    axial, lateral = ld.AXIAL[axis]
    sigma = chosen.get("sigma") or {}
    origin = {"run": doc["run"], "gauges_manifest_sha256": sha256_file(Path(gauges) / gcmd.MANIFEST),
              "strain_manifest_sha256": doc["strain"]["manifest_sha256"], "gauge_kind": chosen["kind"],
              "gauge_labels": list(doc.get("labels", ()))}
    return ld.GaugeStrain(reference_stem=images[0], stems=tuple(images[int(k)] for k in arrays["frame_index"]),
                          axial=tuple(chosen["values"][axial]), lateral=tuple(chosen["values"][lateral]),
                          u_axial=tuple(sigma[axial]) if sigma.get(axial) else None,
                          u_lateral=tuple(sigma[lateral]) if sigma.get(lateral) else None,
                          measure=doc["strain"]["measure"], method=doc["strain"]["method"], axis=axis,
                          gauge_id=chosen["id"], sigma_label=chosen.get("sigma_label"), origin=origin)


# ------------------------------------------------------------------ the table and its folder
def loads_table(record, *, machine=None, columns=None, units=None, machine_options=None,
                link: ld.TimeLink = ld.TimeLink(), speed: ld.StatedSpeed | None = None,
                section: ld.CrossSection | None = None, strain: ld.GaugeStrain | None = None,
                start_step: int | None = None, u_force_machine_n: float | None = None) -> ld.LoadsTable:
    """The loads table of the acquisition record folder `record`. `machine` is the machine's exported table (a
    path, read with `columns`, `units` and `machine_options` of `post.machine_record.read_machine_record`, or a
    MachineRecord); `strain` comes from `gauge_strain`. Raises MachineRecordError, PhotoTimesError or LoadsError
    (all ValueError) with what to give."""
    photos = read_photo_times(record, start_step=start_step)
    if machine is not None and not isinstance(machine, MachineRecord):
        machine = read_machine_record(machine, columns=columns, units=units, **(machine_options or {}))
    return ld.link_loads(photos, machine=machine, link=link, speed=speed, section=section, strain=strain,
                         u_force_machine_n=u_force_machine_n)


def _check_out(out) -> Path:
    p = gcmd.check_output(out, ())
    target = p.resolve()
    for folder in (target, *target.parents):
        if (folder / FRAME_TIMES).is_file() and (folder / JOURNAL).is_file():
            raise Refused(f"output folder: {p} lies inside the acquisition record {folder.name}; a record is never "
                          "written", fix="give a folder outside the record with --out")
    return p


def write_loads(table: ld.LoadsTable, out) -> Path:
    """Write loads.csv, loads.json, the figure (when matplotlib is installed) and manifest.json (last) to the new
    folder `out`; returns it."""
    from kdic.io.runstore import sha256_file  # noqa: PLC0415
    from kdic.release import release_identity  # noqa: PLC0415
    p = _check_out(out)
    release = release_identity()
    figure = loads_out.figure_bytes(table, release)
    doc = loads_out.document(table, release, loads_out.NO_FIGURE if figure is None else sorted(figure))
    files = {"loads.csv": loads_out.csv_text(table).encode("utf-8"),
             "loads.json": (json.dumps(doc, indent=1, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"),
             **(figure or {})}
    p.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        with open(p / name, "xb") as f:
            f.write(data)
    sums = {q.name: sha256_file(q) for q in sorted(p.iterdir()) if q.name != gcmd.MANIFEST}
    with open(p / gcmd.MANIFEST, "x", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps({"files": sums}, indent=1, sort_keys=True) + "\n")
    return p


# ------------------------------------------------------------------ the command
def _together(args, names: tuple[str, ...], what: str) -> bool:
    """True when all options `names` are given, False when none is; some but not all is refused."""
    given = [n for n in names if getattr(args, n.lstrip("-").replace("-", "_")) is not None]
    if given and len(given) != len(names):
        missing = ", ".join(n for n in names if n not in given)
        raise Refused(f"{what}: {', '.join(names)} go together; missing: {missing}", fix=f"give {missing} too")
    return bool(given)


def _table(args) -> ld.LoadsTable:
    _check_out(args.out)
    machine_only = [f"--{q}-{k}" for q in QUANTITIES for k in ("column", "unit")] + [
        "--delimiter", "--encoding", "--decimal", "--header-line", "--force-uncertainty-n"]
    stray = [n for n in machine_only if getattr(args, n.lstrip("-").replace("-", "_")) is not None]
    if args.machine is None and stray:
        raise Refused(f"machine record: {', '.join(stray)} describe the machine's table, but --machine is not given",
                      fix="give the machine's exported table with --machine")
    if args.stroke_end_mm is not None and args.speed_mm_per_min is None:
        raise Refused("stated speed: --stroke-end-mm is given without --speed-mm-per-min",
                      fix="give the constant speed of the pull with --speed-mm-per-min")
    section = None
    if _together(args, ("--width-mm", "--thickness-mm", "--section-source"), "cross-section"):
        section = ld.CrossSection(args.width_mm, args.thickness_mm, args.section_source,
                                  args.width_uncertainty_mm, args.thickness_uncertainty_mm)
    elif args.width_uncertainty_mm is not None or args.thickness_uncertainty_mm is not None:
        raise Refused("cross-section: an uncertainty is given without --width-mm, --thickness-mm and "
                      "--section-source", fix="give the cross-section and its source")
    strain = None
    if _together(args, ("--run", "--gauges"), "strain"):
        strain = gauge_strain(args.run, args.gauges, gauge=args.gauge, axis=args.axis or "y")
    elif args.gauge is not None or args.axis is not None:
        raise Refused("strain: --gauge and --axis need --run RUN and --gauges DIR", fix="give --run and --gauges")
    link = ld.TimeLink()
    if args.offset_s is not None or args.offset_uncertainty_s is not None:
        link = ld.TimeLink(0.0 if args.offset_s is None else args.offset_s,
                           ld.DEFAULT_U_OFFSET_S if args.offset_uncertainty_s is None else args.offset_uncertainty_s,
                           ON_COMMAND_LINE)
    speed = None if args.speed_mm_per_min is None else ld.StatedSpeed(args.speed_mm_per_min, ON_COMMAND_LINE,
                                                                     args.stroke_end_mm)
    options = {k: v for k, v in (("delimiter", args.delimiter), ("encoding", args.encoding),
                                 ("decimal", args.decimal), ("header_line", args.header_line)) if v is not None}
    pick = lambda kind: {q: v for q in QUANTITIES if (v := getattr(args, f"{q}_{kind}")) is not None}  # noqa: E731
    return loads_table(args.record, machine=args.machine, columns=pick("column"), units=pick("unit"),
                       machine_options=options, link=link, speed=speed, section=section, strain=strain,
                       start_step=args.start_step, u_force_machine_n=args.force_uncertainty_n)


def add_parser(sub) -> None:
    p = sub.add_parser(COMMAND, help=HELP, description=HELP)
    p.add_argument("record", metavar="RECORD", help="the folder of a K-DIC acquisition record")
    p.add_argument("--out", required=True, metavar="DIR", help="a new output folder")
    p.add_argument("--start-step", type=int, metavar="N", help="the step whose operator mark was pressed with the "
                   "machine's Start (default: the record's first mark)")
    m = p.add_argument_group("the testing machine's exported table")
    m.add_argument("--machine", metavar="FILE", help="the exported table (text or CSV) of time, stroke and force")
    for q in QUANTITIES:
        m.add_argument(f"--{q}-column", metavar="NAME|#N", help=f"the {q} column: a header name, or #N (Nth column)")
        m.add_argument(f"--{q}-unit", metavar="UNIT", help=f"the unit of the {q} column when the file states none")
    m.add_argument("--delimiter", metavar="CHAR", help="the separator: one character, or comma, semicolon, tab")
    m.add_argument("--encoding", metavar="NAME", help="the file's encoding (for example utf-8, cp949, cp932)")
    m.add_argument("--decimal", choices=(".", ","), help="the decimal mark")
    m.add_argument("--header-line", type=int, metavar="N", help="the header row's line, when the file holds "
                   "several tables")
    m.add_argument("--force-uncertainty-n", type=float, metavar="N", help="the machine's own standard uncertainty "
                   "of force in N, added in quadrature (not included when left out)")
    t = p.add_argument_group("the time link")
    t.add_argument("--offset-s", type=float, metavar="S", help="the machine's time at the start mark (default 0)")
    t.add_argument("--offset-uncertainty-s", type=float, metavar="S", help="its standard uncertainty (default "
                   f"{ld.DEFAULT_U_OFFSET_S:g} s [prop]: two readings on the 11 Nov 2026 records disagree by 0.7 to "
                   "0.9 s)")
    s = p.add_argument_group("without a machine record: the stroke a constant speed implies (marked as derived)")
    s.add_argument("--speed-mm-per-min", type=float, metavar="V", help="the stated constant speed of the pull")
    s.add_argument("--stroke-end-mm", type=float, metavar="MM", help="the stated end of travel")
    c = p.add_argument_group("nominal stress")
    c.add_argument("--width-mm", type=float, metavar="W", help="the specimen's width at the gauge")
    c.add_argument("--thickness-mm", type=float, metavar="T", help="its thickness")
    c.add_argument("--section-source", metavar="TEXT", help="where W and T come from (nominal, caliper, ...)")
    c.add_argument("--width-uncertainty-mm", type=float, metavar="U", help="the standard uncertainty of W")
    c.add_argument("--thickness-uncertainty-mm", type=float, metavar="U", help="the standard uncertainty of T")
    g = p.add_argument_group("strain from a K-DIC run")
    g.add_argument("--run", metavar="RUN", help="a complete run folder of k-dic analyse on photos of RECORD")
    g.add_argument("--gauges", metavar="DIR", help="the k-dic gauges folder of RUN")
    g.add_argument("--gauge", metavar="ID", help="the area gauge to read (needed when the folder holds several)")
    g.add_argument("--axis", choices=("x", "y"), help="the image axis of the pull (default y)")


def _say(text: str, *, error: bool = False) -> None:
    """Print one line on stdout (or stderr): what the stream cannot encode is replaced, so a note that carries the
    export's Korean header names never ends the command in UnicodeEncodeError on a cp1252, cp437 or ascii stream
    (LOADS-FIX2 1, LOADS-FIXR W1). The files written keep every name whole in UTF-8."""
    stream = sys.stderr if error else sys.stdout
    encoding = getattr(stream, "encoding", None) or "utf-8"
    try:
        text = text.encode(encoding, "replace").decode(encoding, "replace")
    except LookupError:
        text = text.encode("ascii", "replace").decode("ascii")
    print(text, file=stream)


def run(args) -> int:
    """`k-dic loads`: 0 when the folder is written, 3 when refused, 1 when an input cannot be read."""
    try:
        table = _table(args)
        write_loads(table, args.out)
    except Refused as exc:
        _say(f"k-dic loads: refused: {exc}", error=True)
        return EXIT_REFUSED
    except (MachineRecordError, PhotoTimesError, ld.LoadsError) as exc:
        _say(f"k-dic loads: refused: {Refused(str(exc))}", error=True)
        return EXIT_REFUSED
    except (gcmd.Failed, OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
        _say(f"k-dic loads: failed: {exc}", error=True)
        return EXIT_FAILED
    except ValueError as exc:
        _say(f"k-dic loads: refused: {Refused(str(exc))}", error=True)
        return EXIT_REFUSED
    for note in table.notes:
        _say(f"k-dic loads: note: {note}")
    if any(str(row["stroke_source"]).startswith(ld.DERIVED) for row in table.rows):
        _say(f"k-dic loads: the stroke is {ld.DERIVED}; it is not a reading of the testing machine")
    _say(f"k-dic loads: wrote {args.out}")
    return 0
