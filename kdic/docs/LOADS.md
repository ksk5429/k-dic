# Force with every photo, and a stress-strain table: `k-dic loads`

`k-dic loads` joins three things that are recorded apart: the photos of a K-DIC acquisition record, the testing
machine's exported table of time, stroke and force, and the strain of a K-DIC run. It writes one row per photo with
the time, the stroke, the force with its uncertainty, the nominal stress and the gauge strain, and a figure. It is
post-processing: it reads the record and never writes into it, and it is not part of the verification record.

Every value carries its unit and its source. A source is one of five:

| Source | Meaning |
|---|---|
| measured by the testing machine | a column of the machine's exported table, interpolated to the photo's time |
| stated by the user | typed on the command line: the time offset, the speed, the cross-section, a column's unit |
| measured by K-DIC | the mean strain over a gauge of a K-DIC run |
| K-DIC acquisition record | the photo's file name and time bracket, and the operator's start mark |
| derived | computed from the others; the column says from which |

## 1. The shortest use

With the machine's exported table:

```
k-dic loads RECORD --machine pull.csv --width-mm 20 --thickness-mm 2 --section-source "caliper, 3 readings" ^
    --run RUN --gauges GAUGES --gauge rect-1 --out loads_out
```

Without one, from the speed set on the machine (the stroke is then marked "derived from the stated speed", and no
force or stress is given):

```
k-dic loads RECORD --speed-mm-per-min 2 --stroke-end-mm 16 --out loads_out
```

`RECORD` is the folder of the acquisition record (it holds `frame_times.csv` and `journal.jsonl`). `RUN` is a
complete run folder of `k-dic analyse` on photos of that record, and `GAUGES` the `k-dic gauges` folder of that run.
The output folder must be new, and outside the record and the run folder.

## 2. The machine's table

The documented generic format is a text file with one header row and one row of numbers per sample, time rising:

```
time (s),stroke (mm),force (N)
0.0,0.0,0.0
0.1,0.00333,0.2
```

The reader also takes what an export usually adds:

- lines before the header (test name, operator, speed), and a row of units under the header (`sec,mm,kN`);
- quoted cells; comma, semicolon or tab as the separator; a decimal comma with semicolons or tabs;
- UTF-8, UTF-16 and the Korean (cp949), Japanese (cp932) and Western Windows code pages;
- header names in English, Korean and Japanese (time, 시간, 時間; stroke, crosshead, disp., extension, position,
  스트로크, 변위, ストローク, 変位; force, load, 시험력, 하중, 試験力, 荷重). A column whose name holds stress, strain,
  speed or rate is never taken;
- for the stroke, the name and the unit together: a column named like a stroke whose stated unit is known and is
  not a length (the machine's elongation in %, such as `스트로크 (신율)` over `%`, or a unit of time or force) is left
  out; a column in a unit K-DIC does not know (`Stroke (Millimeter)`, `변위 (㎜)`) is refused until you give its
  unit with `--stroke-unit`. Of the columns in a length unit, those equal in every row are one signal and the first
  is read (`스트로크` and `변위` of the Shimadzu export); they are compared in mm within half the last printed digit
  of each (0.7 mm beside 0.07 cm is one signal), a blank cell is not compared, and a column blank in every row is
  said to be blank. Two that differ are refused, and you name one with `--stroke-column`. A note says which column
  was read;
- a unit in the header's bracket is read first, then the units row's: a bracket that is a name (`변위 (크로스헤드)`
  over `mm`) gives way to the units row;
- units: time in s, min, ms or h; stroke in mm, µm, cm, m or in; force in N, kN, mN, kgf, gf or lbf;
- rows that hold no number in a column read (a remark, a summary line) are skipped and counted.

What the file does not settle, you state:

| Option | Use |
|---|---|
| `--time-column`, `--stroke-column`, `--force-column` | a header name as written, or `#N` for the Nth column |
| `--time-unit`, `--stroke-unit`, `--force-unit` | the unit, when the file states none |
| `--delimiter`, `--decimal`, `--encoding` | the separator (`comma`, `semicolon`, `tab` or one character), the decimal mark, the encoding |
| `--header-line N` | the header row's line number, when the file holds several tables |
| `--force-uncertainty-n` | the machine's own standard uncertainty of force, in N (section 4) |

The reader never guesses a unit, and never takes a column by its position alone. When it cannot decide, it stops
and says what to give. Examples: `no force column found in the header (Time (s), Stroke (mm), Ch3 (N)); fix: name
it with --force-column`; `2 columns match force (#3 'Force (N)', #4 'Force (N)')`; `the unit of the force column is
not stated in the file`; `the file states N for the force column and the user gave kN`; `the file holds 2 tables
(header rows at: line 2, line 13)`; `time goes backwards at line 11`. `loads.json` records what was read: the
file's name and sha256, the encoding, the separator, each column's number, header, unit, where the unit was stated
and how the column was found, the number of rows and of skipped rows.

This section was first written before any real export was in hand. The testing machine's three exports of the
11 Nov 2026 pulls (dog-bone, open-hole plate, double-notch plate) arrived on 12 Nov 2026 and were checked against
the list in section 6; each item there gives the result. Check every new machine or export setting the same way.

## 3. The time link

The acquisition record holds the time of the operator's start mark (the Enter pressed together with the machine's
Start: the journal's `operator_continue` entry) and, for every photo, when the release command was sent and when
the camera reported the image ready. All are on one clock of the PC.

- **A photo's time** is the middle of its exposure, since the mark. The record does not state it exactly: the
  exposure lies between the release command and the ready event, so its middle lies in that interval less half the
  shutter time at each end. `time_since_start_mark_s` is the centre of this bracket, and `u_photo_time_s` is its
  half-width divided by √3 (a rectangular distribution). For the 11 Nov 2026 records (shutter 0.5 s) the bracket
  is about ±0.44 s, so `u_photo_time_s` is about 0.25 s. Without a sidecar the bracket is the whole capture call.
- **The machine time** is `machine_time_s = time_since_start_mark_s + offset`. The offset is the machine's own time
  at the mark: 0 when Start and the mark were pressed together (the default), positive when the machine started
  first. Its uncertainty defaults to 1 s, a proposal [prop] from the 11 Nov 2026 records: two readings of the
  offset there (the stop at the end of travel in the K-DIC displacement, and the first motion) disagree by 0.7 to
  0.9 s, both within 1 s (until 12 Nov the default was 0.3 s, an operator's reaction time). State both with
  `--offset-s` and `--offset-uncertainty-s`.
- `u_machine_time_s` is the root sum of squares of the two uncertainties (about 1.03 s for the 11 Nov records).
- A record with several operator marks (a stepped test) is linked at its **first** mark by default, and a note says
  so. That is right for a machine that runs its own method of ramps and holds from one Start: on 11 Nov 2026 the
  dog-bone record held six marks, the machine was started with the first, and the second mark fell in the
  machine's second hold. Give `--start-step N` when the Start was pressed with another step's mark.

## 4. Force, stroke and their uncertainty

Force and stroke at a photo are the machine's samples, interpolated linearly to the machine time.

The time uncertainty is carried into the force through the local force rate. `u_force_n` is half the range of the
force over `machine_time_s ± u_machine_time_s`. On a ramp this equals rate × time uncertainty; at a force peak it
stays above zero, where the slope alone would say zero. `force_rate_n_per_s` is the chord slope over the same
window. `u_stroke_mm` is found in the same way.

`u_force_n` holds the time link only. The testing machine's own accuracy (the load cell's class and range) is
added in quadrature only when you state it with `--force-uncertainty-n`; otherwise the column's source says "not
included". On a 20 kN cell at a few hundred newtons this part can be the larger one.

A photo taken before the machine's Start (machine time below 0, such as the reference photos) of a record that
starts at the Start gets the record's first sample, with the source "at rest, before Start": the machine had not
moved. Far from the Start it has no force rate and no time-link uncertainty; within the time uncertainty of the
Start its uncertainty is half the range over the part of the window inside the record. A photo before a record
that starts after the Start, or after the record ends, gets no force: the cell is empty and `force_source` says
why. A photo within the time uncertainty of the record's start or end has its window cut at the record, and a note
says so.

**Without a machine record** (or when its table has no stroke column), `--speed-mm-per-min V` gives the stroke
that a constant speed implies: V × machine time, 0 before the start, and held at `--stroke-end-mm` once reached.
Each such value has the source "derived from the stated speed". It is not a measurement: the machine's real
start, speed and compliance are not in it.

## 5. Stress, strain and the outputs

- **Nominal stress** is force / (width × thickness), in MPa, of the cross-section you type with
  `--width-mm`, `--thickness-mm` and `--section-source` (where the numbers come from; required).
  `--width-uncertainty-mm` and `--thickness-uncertainty-mm` enter `u_stress_mpa` when given.
- **Strain** is the mean over one area gauge of a `k-dic gauges` folder, per frame of the run: the axial component
  along the pull (`--axis y`, the default: eyy; `--axis x`: exx) and the lateral one, with the gauge's sigma. The
  rows are joined by image name, so a run on every second photo fills every second row. The run's reference image
  has strain 0 by definition. `poisson_type_ratio` is −lateral / axial of the two gauge means; it is a material's
  Poisson ratio only where the stress is uniaxial and uniform over the gauge. A gauge whose value has a
  warning-marked input is named in the labels of gauges.json: the mark covers the points the gauge averages (an
  extensometer's two end points), so a marked point that lies only inside the strain window of one of them, outside
  the gauge, is not followed.

| File | Content |
|---|---|
| `loads.csv` | one row per photo; the column names end in their unit; an empty cell has its reason in the row's `*_source` column |
| `loads.json` | schema `kdic-loads/1`: each column's unit and source, every input, the rows, the notes |
| `loads.png`, `loads.pdf` | (a) force and stroke against machine time; (b) nominal stress against axial strain; a footer with the build ("K-DIC 0.1.0.dev1, development build"), the record, and each column's source |
| `manifest.json` | the sha256 of every file, written last |

A header name that the figure's font (DejaVu Sans) cannot draw, such as the export's `스트로크`, is drawn with an
installed font that has Hangul (Malgun Gothic on Windows); without one, the footer gives the column by its position
and unit. The notes printed on the screen replace a character that the console cannot encode with `?` (output piped
or redirected on a Western Windows code page); `loads.json` keeps every name whole.

![Force and stroke at every photo, and the stress-strain curve, of a synthetic pull](figures/loads_example.png)

*Force with every photo and the stress-strain curve of a synthetic pull with a known force law (not a measurement):
(a) the machine's force curve (line), the force at each photo (dots) and the stroke (squares); (b) nominal stress
against the gauge's axial strain. Made by `docs/scripts/loads_example.py`.*

From Python (the functions the window's Results tab calls):

```python
import kdic
from kdic.post.loads import CrossSection, TimeLink

strain = kdic.gauge_strain(run, gauges, gauge="rect-1", axis="y")
table = kdic.loads_table(record, machine="pull.csv", link=TimeLink(0.0, 1.0, "Start pressed with the mark"),
                         section=CrossSection(20.0, 2.0, "caliper, 3 readings"), strain=strain)
kdic.write_loads(table, "loads_out")
```

## 6. What to check on a real machine export

Each item ends with its result on the three exports of 11 Nov 2026 (checked on 12 Nov 2026, read only, by a
script independent of the reader and by `k-dic loads` itself).

1. **Encoding and words.** Open `loads.json` and read `machine_record`: the encoding used and each column's
   header must be legible. A header word that the reader does not know gives "no force column found"; name the
   column with `--force-column`. *11 Nov:* code page 949 (not UTF-8; the reader guesses cp949 from the header words
   and says so); names `Time`, `Force`, `스트로크`, `Stress`, `스트로크 (신율)`, `변위`, `변위 (신율)`. Before 12 Nov
   the four stroke-like names stopped the reader ("4 columns match stroke"); it now reads `스트로크` (section 2).
2. **One test per file.** A batch export can put several specimens side by side (the reader says "N columns
   match force": pick with `#N`) or one under the other (it says "the file holds N tables": pick with
   `--header-line`). *11 Nov:* one table per file, 7 columns in every row; line 1 is a batch label (`"1 _ 1",,,,,,`),
   which the reader passes over.
3. **Units.** Where the unit of each column is stated (header bracket or units row), and whether force is N or kN
   and time s or min. A unit stated nowhere must be typed. *11 Nov:* a units row under the names: `sec`, `N`, `mm`,
   `N/mm2`, `%`, `mm`, `%`. The bracket `(신율)` (elongation) is a name, not a unit.
4. **Time.** The column must be elapsed seconds as a number, 0 at the machine's Start. A clock time (12:34:56) is
   not read. If the export starts before Start (a preload) or the test was started late, state the offset.
   *11 Nov:* elapsed seconds from 0, rising in every row; the crosshead moves from the second row (0.01 s): no
   preload or hold before Start in the table.
5. **Zero and sign.** Whether force and stroke were zeroed before the pull, and whether tension is positive.
   *11 Nov:* stroke 0 at Start; force 0.0012 N, 0.214 N and 0.138 N at Start (open-hole, double-notch, dog-bone:
   the plan had the cell zeroed with nothing gripped); tension positive, never negative. K-DIC does no zeroing.
6. **Sampling.** The interval between rows against the force rate: the table is interpolated linearly.
   *11 Nov:* every 0.01 s exactly (100 Hz, not decimated); the force changes by at most 0.02 N from row to row and
   by at most 0.8 N in 1 s, so the interpolation adds nothing visible.
7. **Numbers.** The decimal mark, and no thousands separator (1,234.5 is not read). *11 Nov:* decimal point, no
   thousands separator, every field quoted; small values are written with an exponent (`8.333333E-06`), which
   the reader reads.
8. **The end.** Whether the table stops at the end of travel or includes the return. Photos after its last row
   get no force. *11 Nov:* each table stops at the end of travel with the force still rising: the plates at
   16.0005 mm (480.04 s), the dog-bone at its 17.0005 mm stroke limit (630.24 s); no return in any table. Photos
   after the last row (plates 36 and 37; dog-bone 15 to 20) and the reference photos before Start get no force.
9. **The load cell.** Its class and calibrated range at the forces of the test; state the standard uncertainty
   with `--force-uncertainty-n`. *11 Nov:* a 20 kN cell; every force was under 160 N (under 1 % of its range),
   where its class is not known: `u_force_n` holds the time link only and says so.
10. **The time link.** The machine's stroke against speed × machine time checks only the machine's own speed,
    not the offset: both are read on the machine's clock. The offset shows where the machine's motion meets what
    K-DIC sees: the first photo with motion, and the stop at the end of travel in the K-DIC displacement. A
    constant shift is the offset. *11 Nov:* the plates moved at 2.000 mm/min, the set speed; the dog-bone's
    machine ran its own method (up to 1 mm, hold 59 s, up to 3 mm, hold 59 s, then 2 mm/min to the stroke limit),
    so speed × time does not hold there at all. On the plates the stop gives an offset of +0.2 to +0.3 s, the first
    motion a bound of -0.5 to -0.6 s: two readings that disagree by 0.7 to 0.9 s, both within 1 s (section 3).
11. **Extra columns.** Stress, strain or a speed computed by the machine from dimensions typed at the machine
    are never read. *11 Nov:* `Stress` is force / 74.48 mm² (dog-bone) or / 76.00 mm² (plates), and the two `%`
    columns are stroke / 95.00 mm: typed values nobody has confirmed, not measurements. `변위` equals `스트로크` in
    every row (one crosshead signal, no extensometer).
