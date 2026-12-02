# kdic-acquire

The acquisition core of k-dic.exe (feature spec 001). BSD-3-Clause, copyright Kyeong-Sun Kim (D-59b).
Lab Release: formal verification in progress. Every record it writes is exploratory (D-59d).

`kdic` never imports `kdic_acquire`, and `kdic_acquire` never imports `kdic` (tested in `tests/test_boundaries.py`).
Runtime dependency: numpy. Extras: `kdic-acquire[ni]` (nidaqmx 1.6.0; the NI-DAQmx driver is installed separately on
each lab PC) and `kdic-acquire[sony]` (comtypes 1.4.17, Windows).

## Command line

```
kdic-acquire list [--json] [--show-serial]            backends, availability, devices, models not in this build
kdic-acquire check <backend> [--device Dev1] [--json] [--show-serial]
                                                       identity and capability card, read-only (no handshake)
kdic-acquire plan-template [--training | --lab] [--sensor-log]
                                                       a run plan to edit (JSON); --sensor-log: the DAQ logs a
                                                       named sensor beside the photos (below)
kdic-acquire plan-template --timed [--simulated] [--every 14.6] [--photos 35 | --duration S] [--reference 3]
                           [--speed 2]                 a timed (continuous) plan to edit (X4-CONT; below)
kdic-acquire run (--plan plan.json | --training) [--root R] [--auto-continue] [--virtual-clock] [--json]
                 [--images-per-step N] [--interval S]
                                                       (--virtual-clock: simulated devices only, enforced;
                                                       --images-per-step, default 3, and --interval, default
                                                       0.5 s, size the --training run only)
kdic-acquire verify <record> [--json]                 sealed / incomplete / damaged, images, clock-tie health
kdic-acquire recover <record>                         interrupted record: INCOMPLETE.txt + checksum list
kdic-acquire copy <record> <second-disk-root>         checksum-checked copy
kdic-acquire root show [--json]                       this PC's lab records folder, its source, usable or not (D-105b)
kdic-acquire root set <absolute folder>               set it once per PC (%PROGRAMDATA%\K-DIC\lab_records_root.txt)
kdic-acquire bringup ni_usb6212 --device Dev1 --read-only [--root ...] [--session s53]
kdic-acquire bringup usb6212-tie --device Dev1 --tie-wired [--edges 20] [--gap 0.5] [--root ...] [--session s53]
                                                       D-69c clock-tie output bring-up (below)
kdic-acquire bringup sony_a7ii [--releases 3] [--shutter 1/15] [--f-number 8] [--iso 100] [--no-write] [--no-probe]
                     [--root ...] [--session s53]      SA2, the a7 II bring-up (D-69b, D-70a; below)
kdic-acquire camera-settings sony_a7ii [--json] [--root ...] [--session s53]
                                                       every a7 II setting, settable or not (no write)
kdic-acquire card-check <record> <card folder> [--root ...] [--session s53]
                                                       did the camera also keep the images? (D-70b)
kdic-acquire exposure-check <file | folder | record> [--roi x,y,width,height] [--json]
                                                       glare and exposure of captured images (X2-GLARE; below)
```

**Glare and exposure check (X2-GLARE, D-167f).** Every image of a run is judged once it is safely saved, and
`exposure-check` judges a captured file, a folder of files or a record (a short test series) before the specimen is
loaded; it reads files only. The check counts, per colour channel (R, G1, G2, B), the photosites at or near the
camera's white level (the analysis reader's rule: at or above white - 0.02 x (white - black)), in the frame and in
the specimen's region (`--roi`, or the plan's `exposure_region`: x, y, width, height in analysis pixels, the Analyse
tab's region of interest), the clusters of clipped cells (scattered spots or patches), the light gradient across
the region (p95 / p5 of the means of 64-pixel blocks), the dark share and each channel's distance from clipping in
stops. It gives a status OK, WARN or BAD and ONE sentence of advice with a number, for example "Green clips on
8.1 % of the specimen, in patches: shorten the shutter by about 2/3 stop or diffuse the lamps." or "Light falls 3.8x
from top to bottom across the specimen: move the lamps to both sides." or that the specimen is under-exposed and by
how much to lengthen the shutter. The exposure change for a clipped colour comes from a colour that is not clipped,
at the same rank (on blue TPU red does not clip; within 0.01 stop of the truth on the 11 Nov 2026 records scaled by
known gains); when every colour clips it is a rough histogram estimate, said as such. The limits are proposals
(`exposure.LIMITS`: clipping WARN from 1 %, BAD from 5 % of the judged cells; gradient WARN from 2x, BAD from 4x;
under-exposure WARN from 1 stop, BAD from 3 stops). **The check never blocks a capture and never raises**: a BAD
image is saved like any other, and an image it cannot read is "not checked" with the reason (an a7 II ARW by the
body's known levels, `sony.rawlevels`; the simulated camera's TIFF). In a run the report is written into the
image's sidecar (`exposure_check`: status, advice, findings, limits, levels and the numbers of the frame and the
region), each image row of `run_end.json` carries `exposure` (status and advice) and `run_end.json` an
`exposure_check` summary of the series, the run sends an `exposure_check` event after each `image_saved` (the
command line prints it; the window's run log shows a WARN or BAD image, and its Live view shows the probe image's
status and sentence). `exposure-check` exits 0 when images were checked, whatever their status, 1 on a bad `--roi`
and 2 when no image could be read. For a kit's own pattern check, `kdic_acquire.clipcheck.clipping_test(mosaic,
black, white, region)` is the same per-channel test as one importable function (numpy only): a test that counts a
2 x 2 cell only when all four photosites clip passed the 11 Nov images, whose green channel alone was clipped.

**Timed (continuous) plan (X4-CONT, D-167f).** For one continuous pull on a testing machine that the operator runs
by hand: N photos at rest, then the run waits for the operator's go (Enter on the command line), given at the same
moment as the machine's Start, then one photo every T seconds for a count or a duration. K-DIC never drives or
reads the machine. `plan-template --timed` prints the plan of the 11 Nov 2026 open-hole and double-notch pulls
(the a7 II without a DAQ at 1/2 s, f/8, ISO 100 in M; 3 photos at rest, 35 photos 14.6 s apart; no machine speed:
the operator types it, for example `--speed 2` as on 11 Nov, since a shipped speed would give a wrong stroke
per photo without a word when the machine runs at another speed);
`--simulated` prints the same plan on the simulated camera in Training, a rehearsal without hardware (the numbers
`--every`, `--photos` or `--duration`, `--reference` and `--speed` go with `--timed` only). The lab plan
ticks no checklist item: set the body, then list the confirmed items in `checklist_confirmed`. In the plan the
programme has the kind `timed` and two steps: `reference` (photos at rest, `interval_s` apart) and the timed step,
`{"label": "continuous pull", "n_images": 35, "every_s": 14.6, "settle": "operator"}`; a plan file may state
`"duration_s"` in place of `"n_images"` (photos at 0, T, 2T, ... within it; the record's plan.json then holds both).
`every_s` is start to start on a grid fixed to the mark: photo k is due at mark + k x `every_s`, so the cadence does
not drift with the camera's cycle (`interval_s` is a gap after a saved photo: the improvised plan of 11 Nov asked
for a 10 s gap and got 14.5 to 14.9 s between photos). The start mark is the journal's one `operator_continue`
entry (its `t_host_ns`, on `host_mono`), made durable at once and told as the event `start_mark`; it is the time
K-DIC received the go, so it differs from the machine's own start by the operator's reaction time, which is not
measured. An `every_s` below the shortest interval the camera can keep is refused at the check, before any record
(R-CAP, naming both numbers): for the a7 II its cycle at the PLANNED shutter plus the exposure check of each file
(`interval_floor_s`, `sony/interval.py`: the planning value of 4.4 s measured at 1/20 s, the longer shutter added,
plus about 0.45 s; 5.3 s at 1/2 s), for another camera its `cycle_s()`; one under 1.25 times that floor
(`timed.CLOSE_FACTOR`, a proposal) is allowed with a warning. A photo whose planned time has passed because the
camera was still busy is taken at once and marked late, and the next photo is back on the grid: none is skipped and
no time is invented. A timed run adds to its record (a run without a timed step is written exactly as before): in
`frame_times.csv` the columns `start_mark_host_ns`, `timed_photo`, `planned_since_mark_ns`,
`started_since_mark_ns` (the photo's read-back), `capture_since_mark_lo_ns`, `capture_since_mark_hi_ns` (the
capture call, release to file received: a bracket, never a mid-point) and `since_mark_note` ("on time", "late: ...",
or for the photos at rest "not provided: taken at rest, before the operator's start mark" with the other cells
empty); the same as `timed` in each image note and in run_end.json's image rows; `timed` in run_end.json (the mark,
the photos planned and saved, the late photos, the stated speed and the stroke per photo); and README lines for the
series, the mark and the late photos. `machine_speed_mm_per_min` in the plan (timed programmes only) is the
operator's statement of the speed set on the machine; the start prompt shows it, so that the operator checks it
against the machine before the go. A timed plan without it runs (a rehearsal needs none): the printed template
carries the key empty with a one-line hint (`machine_speed_hint`, dropped when the plan is read), and the check's
warning and the start prompt say that the record will hold no stroke at each photo. The README and run_end.json give it as that statement ("not measured, not set and
not checked by K-DIC") and the stroke per photo it implies (speed x `every_s`) as a derived
value, never as a measurement. The analysis side's loads reader (X3-LOADS, `k-dic loads`) takes the same journal
entry as the mark.

**Camera power and drop-outs (X5-DROP, D-167f).** On 11 Nov 2026 the a7 II dropped off USB twice (power save,
battery or cable) and the run refused. Two things answer that. (1) Before a series, the check reads what the body
reports of its power and says it in one line among its warnings (`camera power: ...`; the command line prints it
before the start, the window shows it with the check): the battery level (property 0xD218), or that the body did not
report it ("not readable"), marked LOW when the planned duration at the bench drain rate (up to 40 % per hour in PC
Remote, 23 Oct 2026) would take it under the 10 % at which a release is refused; with the reminders that the body
does not charge over USB while it is switched on and that Power Save Start Time (the body's Setup menu) should be
set long, for example 30 min. The line is kept in the record (journal `camera_power`, manifest.json `camera_power`,
README). (2) During a series, a camera that stops answering no longer ends the run: the photo under way is recorded
as missed with its reason, the run says what to check (event `camera_dropout`; the command line and the window's run
log print its sentence), tries to connect again every 2 s for the plan's `camera_reconnect_wait_s` (seconds; 120
when the plan does not say; 0: do not wait, the run ends at once as before; at most 3600) and goes on with the next
photo (events `camera_waiting`, `camera_back`). Every photo already saved is kept. A timed plan keeps its grid: a
photo whose planned time passed while the camera was away is recorded as missed too, never taken late and never
renumbered, and the next photo is taken at its own planned time. The body that comes back must be the one the run
started with (model and serial number, compared and never printed); it is found by its hardware id and handshaken
again behind the same PTP guard, and no setting is written again, so a body that came back with other settings is
refused by the gate before the next photo (R-PLAN). The record is then sealed like any completed run and states the
gap: `frame_times.csv` gains the columns `photo_status` ("saved" or "missed") and `photo_note` (why a photo was
missed; "first photo after camera drop-out N ..." on the first photo after a gap), with one row per missed photo
that has no file name and no time (a timed photo keeps its `planned_since_mark_ns`), so a reader of
`frame_times.csv` takes as photos only the rows that have a file name; `run_end.json` gains
`camera_dropouts` (each gap: the frame, the cause, the host times lost and back, the tries, the missed frames) and
lists each missed photo as an image row of status "lost" with the reason; a completed step that lost photos says so
(`n_images_saved`, `n_images_missed`); manifest.json states the rule and where the gaps are listed (it is written
before the first photo); the README names each gap. If the camera does not come back within the wait, or the
operator stops the run while it waits, the run ends as it always did for a lost device or a Stop: a lost camera
leaves the record incomplete, with every file written so far and its checksum list, never sealed and never lost. A
camera that cannot open its link again (the simulated camera; a transport handed to `A7iiCamera`) and a plan with a
wait of 0 run and are recorded exactly as before. A DAQ that stops answering still ends the run. The return of the
real body after power save, a battery change or a cable put back is built on the recorded fake transport only and is
to be confirmed at the bench.

**The camera at the open (ACQ-FIX 6, X5 Q9).** The two drop-outs of 11 Nov came as `run` opened its devices
(R-DEVICE: the body was off, power save). `kdic-acquire run` now waits for a camera that Windows does not list
or cannot open as the run opens it, with the same wait (`camera_reconnect_wait_s`; 120 s when unset; 0: the
refusal comes at once as before), a try every 2 s and the same sentences (events `camera_dropout`,
`camera_waiting`, `camera_back`, printed before the check; no record exists yet, `kdic_acquire.openwait`). A
camera that does not answer within the wait is refused R-DEVICE as before, the wait and the tries named. A body
that answers with an error, or a session another program holds (R-LOCK), is refused at once as before. The
R-DEVICE fix now names Power Save Start Time (`refusal.CAMERA_CONNECT_FIX`). Ctrl+C ends the wait as a Stop
does (R-STOP, exit code 1, no record; ACQ-FIX2 4), and the first sentence says so.

**a7 II bring-up SA2 (D-69b, D-70a).** `bringup sony_a7ii` (`kdic_acquire.sony.bringup`, record half
`sony.sa2_record`) needs the author's go-ahead in `kdic_acquire.approvals` (`sony_a7ii`: D-69b for releases;
`sony_a7ii_settings`: D-70a for settings writes, not needed with `--no-write`), never a flag or plan field; without
it no device is opened. On one WPD connection found by the hardware id 054c:0a6a, every PTP operation through
`sony.guard.GuardedTransport`: identify (GetDeviceInfo), the handshake, every property descriptor (code, name,
settable flag, allowed values, current value: `descriptors.json`), the settings step (each D-70a setting of the
bring-up plan written only where the camera declares it settable and lists the value, a setting already at its value
first written to the neighbouring listed value and back unless `--no-probe`, each read back in two equal 0x9209
reads: `settings_write.json`; a refused write or a differing read-back ends it before any release), the read-back
against the plan (M, ISO 100, f/8, 1/15 s, RAW, MF, single, 3:2), `--releases` releases through the plug-in's
release path, each file checked by kdic_acquire's own ARW check and by kdic's per-file conditions in a child
interpreter (`python -I`, a subprocess boundary: kdic_acquire never imports kdic), what the protocol shows of a
copy on the camera's card (it does not show it: the shot's StorageID, the properties the release changed), the
release-to-file latencies, and every capability VERIFIED or FAILED with its evidence. One record
`<date>_a7ii_sa2_<session>_<HHMMSS>`, sealed when it ran to its end (PASSED or NOT PASSED), incomplete on a
refusal or a lost body. `camera-settings` lists the descriptors with no plan (PriorityMode 1 for the handshake and
0 at the end are its only writes) into `<date>_a7ii_settings-list_<session>_<HHMMSS>`. On the lab's a7 II in M mode
the camera declares only quality, white balance and drive settable over USB: the exposure (shutter, F-number, ISO),
focus mode, exposure program and exposure compensation are set on the body (the lab's a7 II
settings listing of 2026-10-26); the bring-up records them declined.

**Camera control, connection and a hung session (bench 2026-10-26).** At the end of every session (bring-up,
listing, run, series), and when opening fails after the handshake (also when a run's DAQ then fails to open), K-DIC
sends PriorityMode 0xD25A = 0 (libgphoto2's 'Camera' value; 1 is 'Application') where the USB link still answers;
whether this frees the body's buttons is to be confirmed at the bench. The outcome, as sent and answered, is in the
bring-up's `results.json` (`camera_control`), the listing's README and run_end. When the 0 could not be sent (after a
lost link) or was not answered OK, the console says so (`camera: ...`) and the error says so: the camera's buttons
may not respond until you **switch the camera off and on**. A camera that is not found is refused R-DEVICE
with the camera's own fix: switch it on, MENU > Setup > USB Connection = PC Remote, a direct USB data cable, and close
Windows Photos. A WPD session that Windows reports hung (HRESULT 0x802A0006, E_WPD_DEVICE_IS_HUNG; at the bench
Windows Photos and its background process held it) is refused R-LOCK while the session opens and ends a run as the
device lost, both naming the hang and its fix: close Windows Photos (and its background process) and any other camera
program, then switch the camera off and on. `card-check` reads the camera's card in the PC's
card reader (never through the camera) and compares each image of a record by camera file name, size and sha256,
into `<date>_a7ii_card-check_<session>_<HHMMSS>`. Only an identical file counts as a copy: a file with an image's
name but other bytes (an older or reused card, a reset file number) is reported as such ("no copy shown" or within
"partly"), never as "yes". Copies are looked for by camera file name only, so "no" says that no file of these
names is on the card. A run's images kept under `camera/rejected/` were released too and are checked with the others.
The record names the card it read (volume label, file system, capacity, drive type; the
volume serial in its manifest.json), so that with two cards in use a later reader can tell which one was checked.

**Clock-tie output bring-up (D-69c, SA2).** `bringup usb6212-tie` (`kdic_acquire.ni.tiebringup.tie_bringup`)
writes only the reserved line port1/line0 and reads it back on the reserved input ai7 (DIFF, +-10 V), with the
wiring of `validation/monitor_speckle/TIE_WIRING.md` (PFI 0/P1.0 terminal 1 to AI 7 terminal 31, AI 15 terminal 32
to D GND terminal 5, nothing else). It refuses another DO line, any AO channel, another AI channel and an odd edge
count before the driver is asked anything; it needs the author's decision for `ni_usb6212` in
`kdic_acquire.approvals` (R-OUTPUT otherwise, before any record; not in this build until the tie bring-up passes,
D-77b). It checks a 0.5 s baseline (the line's
pulled-down low level) before it creates the output task, writes `--edges` edges `--gap` s apart (each bracketed by
QPC stamps, the level checked within 0.1 s of each write and again before the next; a line left high is written
low), then finds every edge on
ai7, checks its level (high 4.3-5.6 V, low -0.2-0.2 V, from NI's USB-6212 specifications) and fits the host-DAQ tie
(health view). One record `<date>_usb6212_tie_<session>_<HHMMSS>` with README, `results.json`, `markers.csv`,
`edges.csv`, raw ai7 codes and SHA256SUMS; sealed when it ran to its end (PASSED or FAILED in the README), incomplete
on an error (a line that may be high is first written low). Exit 0 only when sealed and PASSED. The read-only
bring-up never creates an output task, whatever `approvals` holds, and the backend never drives a line of the real
6212 other than port1/line0, whatever a run plan names as its tie line (R-OUTPUT).
Exit codes: 0 done; 1 refused or incomplete; 2 usage error, damaged or not a record. Serial numbers are hidden in
the output unless `--show-serial`; they are written only inside records.

## Sensor log beside a photo series

A plan may give its DAQ a `sensor_log` instead of the clock-tie `daq_plan` (never both): the DAQ then reads the
sensors the plan names as wired, for the whole photo series. `kdic-acquire plan-template --sensor-log` (with
`--training` or `--lab`) prints one to edit. Each sensor entry names its analog input (`physical`, `ai0` to `ai6`;
`ai7` stays the reserved clock-tie input), a `name`, what it `measures`, its `unit`, its scale and offset
(`volts_per_unit` and `zero_v`, entered as the data sheet or the calibration prints them: value = (volts - zero_v) /
volts_per_unit), the `source` of those two numbers (required), its expected range in that unit (`expected_min`,
`expected_max`), its `terminal` configuration (`DIFF`, `RSE` or `NRSE`, as the sensor is wired) and its input range
(`range_v`, default 10). The template's example is a Seika NA2-10 inclinometer with the maker's data-sheet values,
stated as such: 200 mV per degree, about 2.5 V at level, output 2.5 V +- 2 V over +-10 deg, external supply 9 to
30 V; they are not a calibration of the lab's own sensor. An input the plan does not name is treated as unconnected:
it is not read and nothing is stored for it.

- **Analog inputs only.** A logging run creates one analog-input task and nothing else: no digital, analog or counter
  output, no write to any line, on a simulated device as on the real one, and no hardware clock tie (D-69c, D-77b:
  not approved). The clock-tie stream (`daq/`) does not exist in such a record.
- **Software-timed on the host clock.** `sensor_log.rate_hz` (default 10, at most 100) is the stated scan rate: one
  on-demand scan of the named inputs per period, without the DAQ sample clock. Every scan is stored with the
  host-clock bracket (`host_mono`, integer ns) of its own read call, so the times in the record are the measured
  ones; a scan that could not start on time is counted as late. **Photos and sensor scans line up by the host clock
  only (tens of milliseconds), not by a hardware tie**; the record's README says so in these words.
- **The range check.** Before the series (at `check`, before any record) each named input is read 10 times. An input
  at the rail of its range (at or beyond 1.03 x the input range read back, 10.3 V on +-10 V; the author's
  miswired sensor sat flat at about +-10.4 to 10.9 V on 11 Nov 2026) or outside the sensor's expected range gives a
  plain warning in `CheckReport.warnings` (the command prints `warning: ...` before the first image; the window
  shows the check's warnings). The series still runs. In the record every scan carries its flags: a `RAIL` scan
  keeps its raw volts and gets **no** scaled value; an `OUT_OF_RANGE` scan keeps its value with the flag. The counts
  are in `run_end.json` (`counters.daq.sensor_log`) and in the README (`FLAGGED, not plain measurements: ...`). A
  flag that comes or goes during the series is announced as a `warning` event.
- **Data origin.** The logging device counts like every device: an NI simulated device or the simulated DAQ beside a
  real camera is refused (R-TRAIN), and a simulated record never goes under the lab records folder.

| File | Written | Content |
|---|---|---|
| `sensors/sensors.json` | at start | `kdic sensor_log 1`: the stated rate, each named sensor (input, unit, scale, offset, formula, source, expected range), the terminal configuration and input range the device read back, the rail level, what the flags mean, the check before the series (each input's mean, spread and flag, and the warnings shown) and the host-clock statement |
| `sensors/samples.csv` | live | per scan: `scan_index`, `read_host_lo_ns`, `read_host_hi_ns`, then for each sensor `<name> raw [V]` and `<name> [<unit>]`, and `flags` (`<name>:RAIL`, `<name>:OUT_OF_RANGE`) |
| `sensors/photos.csv` | per image | per saved photo: its host bracket (the release command's where the camera gives one, else the capture call's; `photo_time_basis` says which), the scan nearest to it on the host clock with its bracket and the gap in ms, and that scan's values and flags; a selection of a scan, never a value computed between scans |

The read-only bring-up (`bringup ni_usb6212 --read-only`) is a different thing and is unchanged: it reads with
nothing wired, and its sentence "Nothing was wired to the device" belongs to it alone; a logging run's record says
what the plan names as wired.

## Python API (what the GUI calls)

```python
from kdic_acquire import registry, clock
from kdic_acquire.plan import RunPlan, Programme, CameraSettings, DaqPlan, DaqChannel
from kdic_acquire.run import Acquisition, open_devices, RunEvent, CheckReport, RunResult
from kdic_acquire.refusal import Refusal
from kdic_acquire.verify import verify_record
from kdic_acquire.record import copy_record, recover_record
from kdic_acquire.tiehealth import tie_health
from kdic_acquire.roots import RootPolicy
```

**Devices.** `registry.discover() -> list[BackendInfo]` reads the entry-point group `kdic_acquire.backends`
(`fake_camera`, `fake_daq`, `ni_usb6212`, `sony_a7ii`); `registry.backends(kind)`, `registry.get(backend_id)`,
`registry.not_in_build()` (Canon EOS R7, machine-vision cameras, HBM QuantumX, RS 2 telemetry),
`registry.discovery_problems()`. A `BackendInfo` has `backend_id`, `kind` (`camera`, `daq`, `motion`), `model`,
`label`, `simulated`, `probe() -> Availability(state, message, fix, link)` (files and device lists only; never
opens a device), `open(clock, **options) -> device`, `discover() -> list[dict] | None`, and `identify(clock,
**options) -> device | None` (a read-only open for the device test, FR-009; `None` means use `open`; the a7 II's
reads GetDeviceInfo only, no handshake and so no PriorityMode write).

Every device has `identity: DeviceIdentity` (`model`, `serial`, `firmware`, `driver`, `driver_version`, `simulated`,
`data_origin`, `token`) and `capabilities() -> tuple[Capability(name, status, evidence, ...)]`; `status` is
SUPPORTED (only with evidence), UNSUPPORTED, UNVERIFIED or SIMULATED, to be shown in words.

- Camera: `checklist() -> tuple[ChecklistItem(item_id, text, menu_path)]`, `read_settings() -> dict[str, Reading]`,
  `capture(frame_index) -> Capture`, `check_file(bytes) -> FileCheck`, `cycle_s() -> (seconds, basis)`,
  `bytes_per_image()`, `close()`; optional `on_step(index, label)` and `write_settings(settings, names,
  rows_out=None) -> tuple[dict]` (the a7 II: D-70a, rows written / unchanged / declined / refused / differs /
  interrupted; `rows_out` receives each row as it is made); the fake camera has no
  `write_settings` (a plan with `camera_writes` is refused, R-CAP) and has `live_frame() ->
  LiveFrame(pixels, t_host_ns, label="PREVIEW")` (the a7 II's live view is HDMI, outside this package).
- DAQ: `configure(DaqPlan) -> readback dict`, `start()`, `read() -> AiBlock | None`, `outputs_permitted() -> (bool,
  reason)`, `write_tie(level)`, `stop() -> dict`, `close()`.

**Plan.** `RunPlan(mode, purpose, camera, programme, camera_settings=CameraSettings(), daq=None, daq_plan=None,
camera_options={}, daq_options={}, checklist_confirmed=(), overrides=(), camera_writes=(), operator=None,
session_token="kdic", records_root=None, build_label=<default>, release_label=<default>, block_id="block01",
view_id="view1")`; `to_json()`, `from_json()`. A plan that states no labels gets D-59d's preview name with the
engine's version, "K-DIC <kdic.__version__> acquisition preview", and `kdic.release.LABEL`; kdic_acquire never imports
kdic, so both are read once per process by a `python -I` child, and a frozen build refuses such a plan (R-FORM)
instead (the window's plans state both labels).
`camera_writes` (D-70a, FR-013a) names settings of `camera_settings` that K-DIC writes over USB before the gate
reads them back (`program`, `shutter_s`, `f_number`, `iso`, `white_balance`, `drive`, `focus_mode`, `quality`,
`raw_type`, `exposure_comp`; each once, each with its planned value); the camera writes one only where it declares
the property settable and lists the value, and a declined, refused or differing write refuses the run at check,
before any record (R-WRITE). Each image note then carries `settings_written`: every write of the run, each row
with the check it came from (`check`: 1, 2, ...; a second check finds a setting already written "unchanged"). A
write cut short by an error (a device lost during its read-back) is kept as "interrupted", after "not read back", and
any failed check, refused or not, leaves the run unchecked (journal `check_failed`), so `run()` checks again.
`open_devices` gives a real camera the plan's `camera_writes` as `writes`, so the a7 II's PTP guard lets a settings
write reach the body only for those (a plan's `camera_options` never name `writes`: R-OUTPUT). `width` and `height`
(the simulated camera's raster) are the only `camera_options` keys a plan may set: any other key is refused before
any device is opened (`devopen.PLAN_CAMERA_OPTIONS`). `CameraSettings.program`,
`white_balance` and `exposure_comp` are optional: read back only when planned. The lab's a7 II accepts only
`quality`, `white_balance` and `drive` over USB in M mode; plan the exposure, focus and program as the body is set
(writing them is declined: R-WRITE).
`Programme.static_series(n_reference, holds, interval_s, settle_s)`, `Programme.load_steps(n_reference, steps,
n_images, interval_s, settle="operator" | seconds)`, `Programme.timed(n_reference, every_s, n_images=N |
duration_s=S)` with `RunPlan(machine_speed_mm_per_min=...)` (X4-CONT; `timed.template()` is the shipped plan);
`RunPlan(camera_reconnect_wait_s=...)` is the wait for a camera that dropped out (X5-DROP; 120 s when not set). `DaqPlan(rate_hz=10000, channels=(DaqChannel(physical, name,
range_v),), tie_ai_channel="ai7", tie_do_line="port1/line0", marker_interval_s=1.0, marker_jitter_s=0.2,
marker_pulse_s=0.02, marker_seed=0)`. `daq=None` means "traditional DIC: no DAQ time".
`sensor_log=SensorLog(rate_hz=10, sensors=(Sensor(physical, name, measures, unit, volts_per_unit, zero_v, source,
expected_min, expected_max, terminal="DIFF", range_v=10),))` (`kdic_acquire.sensors`) makes the DAQ log the named
sensors on the host clock instead of running the clock-tie stream (then no `daq_plan`; "Sensor log beside a photo
series" above). Every block setting is
planned: a `CameraSettings` with `shutter_s`, `f_number` or `iso` left `None` is refused (R-PLAN, FR-011).
`overrides` must stay empty: only a failed P10 check may be overridden (FR-021) and P10 is not built, so any
listed override is refused at check (R-OVERRIDE); the settings gate itself has no override. A plan never
carries an approval to drive outputs on real hardware: any `*approv*` key in the plan, `daq_plan`,
`camera_options` or `daq_options` is refused (R-OUTPUT). Outputs on a real device (6212 DO writes, a7 II
releases) are enabled only by the lead in `kdic_acquire.approvals` after the author decides and the device's
bring-up passes. This build holds D-69b for `sony_a7ii` and D-70a for `sony_a7ii_settings` (D-77a: SA2 passed at
the bench, the lab's a7 II SA2 bring-up record of 2026-10-26, named by the first test of `tests/test_sa2_bringup.py`), and
not D-69c for `ni_usb6212` until the tie bring-up passes (D-77b; `tests/test_approval_d69c.py`).

**Run.** `camera, daq = open_devices(plan, clock)`, then
`acq = Acquisition(plan, camera, daq, clock=clock.HostClock(), on_event=fn, operator=fn, root_policy=None,
stage=None)`. `stage(step_index, step) -> dict | None` sets up each step before its settle (for example a display
showing the step's target, D-69b); what it returns goes with every image of the step, into the sidecar's
`programme.stage` and run_end's `images[].stage`, and a refusal it raises ends the run like any refusal.

- `acq.check() -> CheckReport(root, data_origin, gate, cost, daq_readback, tie_outputs, warnings,
  settings_written)` runs every check that can stop a run (overrides, mode and roots, a simulated clock with real
  devices, DAQ configuration, disk, then the plan's settings writes, settings gate and checklist) and writes no
  record (the plan's `camera_writes` go to the camera here, after every check that needs no write and before the
  gate reads the settings back; a refusal after a write names the settings written and lists them in
  `details["settings_written"]`, AS-05); a
  failure raises `Refusal` (`rule_id`, `cause`, `fix`, `next`; `to_dict()`) and leaves the run unchecked, so
  `run()` checks again rather than use an earlier check.
- `acq.run() -> RunResult(state, path, n_saved, reason, refusal, checksums_ok, n_files, stop, steps_completed,
  steps_not_taken)` blocks until the end; run it in a worker thread. `state` is `sealed` or `incomplete`. A
  refusal before the first image raises `Refusal` and creates no folder; one during the run ends it incomplete
  with `result.refusal`.
- `acq.request_stop(reason)` (thread-safe; also `False` from `operator`): the operator's Stop. The image in flight
  finishes. After at least one full step of the plan (every image of it saved; the reference step counts) the end
  is clean: the record is **sealed**, `reason` is `"stopped by the operator"`, `refusal` is None, `stop` holds the
  four R-STOP texts, and `steps_completed` / `steps_not_taken` list the steps (each not-taken step `cut short` or
  `not started`; the images of a step cut short stay, each with a `note` in `run_end.json`). A Stop before the
  first full step ends **incomplete** with `refusal` = `stop` = R-STOP (spec 001 FR-020, FR-030, SC-005; D-68a).
  Forced ends (a settings mismatch, a device error or disconnect, Ctrl+C, a kill, a power cut) stay incomplete.
- `acq.log_action(kind, **data)`: record a GUI action in the journal (FR-023); `journal.rebuild_plan(path)`.
- `operator(prompt: dict) -> bool` is called from the run thread at each `settle="operator"` step with
  `{step_index, label, text}`; block until the user answers; return False to stop.
- `on_event(RunEvent(kind, t_host_ns, data))` is called from the run thread and the DAQ timer threads; marshal to
  the GUI thread. Kinds: `checked`, `refusal`, `record_created`, `acquiring`, `step_staged` (only when a
  `stage` is given: `step_index`, `label`, `stage`), `operator_prompt`, `step_started`,
  `image_command`, `image_received`, `image_saved`, `image_rejected`, `step_completed`, `marker`, `daq_block`,
  `stopped` (the R-STOP texts and `outcome`: `sealed` or `incomplete`), `sealed`, `incomplete`. `sealed` and
  `incomplete` carry `end_reason`, `stopped` (bool), `steps_completed` and `steps_not_taken`.

**After the run.** `verify_record(path) -> VerifyReport(state, problems, n_files, manifest, run_end)` with
`images()` (received, saved, lost, rejected), `end_reason`, `steps_not_taken` and `to_dict()`; `copy_record(src, dst_root)`;
`recover_record(path) -> RecoverResult(path, state, wrote, note)` for a record whose program was killed or lost
power (call it when K-DIC opens or closes such a record). It writes only into K-DIC records (a K-DIC manifest
format, or with no readable manifest a `plan.json` that parses as a run plan; anything else is `not_a_record`),
refuses with `RecordInUse` while the record's writer is alive (it holds `.kdic_writing`) or a file is open for
writing, and its README is built from the record's own plan, devices and manifest. A record whose seal had
finished (README sealed, run_end clean, every file read-only) and that lost its SHA256SUMS since verifies `damaged`
and recovery writes nothing into it (AS-06);
`tie_health(path) -> dict` (marker counts, bracket widths, edges missing, links refused as ambiguous, the tie
fit with residuals and its uncertainty, per 300 s window): a health view, never written into the record. Its
`status` is `ok`, `suspect` (the fit is given, but pairs lie outside their bracket or links were refused; `reason`
says which, and `verify` prints a `clock tie SUSPECT` line) or `not provided`. A record cut before the DAQ stop
wrote `daq/events.csv` (a kill, a crash, a power cut) reads `not provided`, naming the missing file, in `verify` and
`verify --json`, before and after `recover`. A DAQ record cut before the DAQ start wrote `daq/timebase_raw.json`
(its manifest names the DAQ) reads `not provided`, saying that tie file is missing and the record incomplete, with
D-74a's label; where SHA256SUMS lists that file, the record is damaged and the line says so, as verify's state does.
A record whose manifest.json cannot be read says so and that whether it has a DAQ is not known; only a record without
a DAQ reads `traditional DIC: no DAQ time`. `kdic_acquire.verify.tie_file_missing(path)` gives the missing-file text
alone (the window's DAQ line).

## Record layout (one dated write-once folder per run)

`<root>/YYYY-MM-DD_<devices>_<purpose>_<session>_HHMMSS/` under this PC's lab records folder (lab hardware; D-105b)
or `%USERPROFILE%\Documents\K-DIC\training` (training; refused under the lab records folder). Each PC sets its lab
records folder once with `kdic-acquire root set <absolute folder>` (kept in `%PROGRAMDATA%\K-DIC\lab_records_root.txt`,
for every user; an existing local folder, never inside the install, a temporary or cloud-synced folder, a record or
the training folder, never holding the training folder or a training or simulated record); `kdic-acquire root show`
prints it and its source. An installed copy without the `kdic-acquire` command (the frozen bundle) shows and sets it
on the window's Acquire tab (Mode step: the Lab records folder line and the Set lab records folder button, the same
`cli_root.show_lines` and `cli_root.root_set` code with the same refusals), and there every text names that route
instead of the command (`rootroute`). Without a setting the lab PC keeps `F:\RESEARCH\raw_data`, where that folder exists; on any
other PC lab-hardware records are refused (R-ROOT, naming `root set`) until one is set, and `--root` only names a
folder under it. The root is resolved and checked before any device opens (`run`, the window's Check, Start and
probe, `validation/monitor_speckle/run_series.py`; the bring-ups too), and again just before the record folder is made (each bring-up by its
command's policy, after the device opened), and the writer of a lab-hardware record never creates its records folder
(only the record's own folder inside it), so a lab records folder removed after the check is refused, never
recreated. Each lab record's `manifest.json` names its folder and that folder's
source (`records_root`: setting file, this PC's default, or explicit), so a copy keeps where it was written. Roots are
compared without `\\?\` prefixes, with an admin share of this PC as its drive, and by file identity. A records folder
that is a record or lies inside one (SHA256SUMS, `.kdic_writing`, INCOMPLETE.txt, run_end.json or a K-DIC manifest
in it or above it) is refused R-ROOT, for runs, bring-ups and every other record writer; the bring-ups,
`camera-settings` and `card-check` follow the lab root policy, as a run does; the session token is letters, digits
and '-' only (R-ROOT otherwise), so the record is always one new dated folder directly under the root; `copy_record`
refuses (R-ROOT) a destination that is a record or lies inside one, its own source included (lead ruling 43, AS-01
to AS-03):

| File | Written | Content |
|---|---|---|
| `manifest.json` | at start | `kdic acquisition_manifest 1`: mode, data_origin, build and release labels, exploratory, contract_status, host clock record, master clock id, DAQ link or "N/A (no DAQ): traditional DIC, no DAQ time", settings gate rows, cost, labels |
| `plan.json`, `devices.json` | at start | the plan; each device's identity, capability card (with sha256) and checklist; models not in this build |
| `journal.jsonl` | live | every action and lifecycle step, in order |
| `camera/img_NNNNNN.<ext>` + `.json` | per image | the image as received (written `.part`, fsync, renamed) and its FRAME_SIDECAR v2 draft sidecar: read-back with its bracket, per-file check, timing entries on `host_mono`, step and hold |
| `camera/rejected/` | per refused file | a file that failed the per-file check (never a measurement image) |
| `frame_times.csv` | live | per image: host brackets of read-back, capture, written, durable; marker before it; DAQ time "not provided" with its reason; in a timed run also each photo's time since the start mark (X4-CONT); in a run that waits for its camera also `photo_status` and `photo_note`, with a row for each photo missed in a camera drop-out (X5-DROP) |
| `daq/timebase_raw.json`, `daq/epoch.json` | at DAQ start | FRAME_TIMES v2 draft producer file (channels, scan order, coerced rate, ai_conv_rate, delays, scaling, tie line and channel); the AI-start bracket (DAQ t = 0) |
| `daq/ai_int16.bin`, `daq/blocks.csv` | live | raw int16 codes interleaved in scan order; each read's first index, count and host bracket |
| `daq/markers.csv`, `daq/events.csv` | live / at end | each tie DO write's host bracket; each edge found on the tie AI copy (sample index + fraction) linked to its marker where one link only is possible (the edge lies where the write's host bracket puts it, counted from the AI-start bracket and then from the last link); otherwise `edge_missing` (no edge there) or `ambiguous` (more than one link possible, none made), and an edge without a marker is `unpaired` |
| `simulation/truth.json` | at end, fakes only | imposed displacement per image; the fake DAQ's planted epoch and rate |
| `run_end.json` | at end | clean, end reason ("programme completed", "stopped by the operator", or why it was interrupted; a DAQ error at the end, such as a failed stop, a driver error or a failed closing marker, makes the end interrupted and is named first, followed by "(after: ...)" when the run would otherwise have ended clean), counters (images and steps), `steps_completed`, `steps_not_taken`, `stop` (R-STOP texts or null), every image as saved, lost or rejected (received and durable apart; a `note` on each image of a step cut short) |
| `README.md` + `SHA256SUMS` | clean end (the programme finished, or the operator's Stop after a full step) | then every file read-only: the seal; the README states the end reason, the steps completed and the planned steps not taken, and its sealed line says the seal holds only with SHA256SUMS, no INCOMPLETE.txt and every file read-only (a seal cut after the README leaves that line; INCOMPLETE.txt then says it does not hold). A seal whose read-only step fails, or a full disk while run_end or the journal is written, ends the run incomplete with its reason, frees the lock and returns the RunResult; after a failed read-only step the seal's SHA256SUMS stays and INCOMPLETE.txt says it lists every file but the mark (AS-08, AS-09) |
| `README.md` + `INCOMPLETE.txt` + `SHA256SUMS` | any other end | INCOMPLETE.txt (reason, write-time hashes) first,
then the checksum list over the files present; never read-only, never sealed (FR-029, FR-030) |

A run killed outright leaves no `run_end.json` and no list; `verify` reports it incomplete and `recover` writes
INCOMPLETE.txt, a README if missing, and SHA256SUMS. **A consumer never takes SHA256SUMS as "sealed"**: sealed
is SHA256SUMS matching, `run_end.json` clean, no `INCOMPLETE.txt`, and every file read-only (`verify_record`).
A copy that drops the read-only attribute (zip, content-only sync) therefore reads incomplete; copy records with
`copy_record`. The writer holds `.kdic_writing` open from the folder's creation until its seal or mark; a kill
leaves it behind. It is no record content: it is never listed or compared, and a consumer ignores it.

A camera that may not release on its body (`Camera.release_permitted()`, false for the real a7 II in a build
without D-69b in `kdic_acquire.approvals`) is refused at check (R-OUTPUT, camera wording) before any record, and the
CLI refuses such a plan before it opens any device.
