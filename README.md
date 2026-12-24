# K-DIC

K-DIC: the author's own 2D DIC software, BSD-3-Clause, written independently from published methods.

Author: Kyeong-Sun Kim.

**Status: development preview, version 0.1.0.dev. This is not the K-DIC Lab Release 1.0.** The final verification
run of K-DIC has not been done, its pass marks are not yet fixed, and no person has tested this preview. Do not rely
on its results. The Lab Release 1.0 will follow in this repository.

The program names itself "K-DIC Lab Release 1.0 (0.1.0.dev1)" in its About window and in its reports, with the label "Lab Release: formal
verification in progress". This build is a development preview, version 0.1.0.dev, toward that release: its final
verification run has not been done, and no person has tested it.

The steps that are left are on the [milestones page](https://github.com/ksk5429/k-dic/milestones); on 25 Dec 2026 none
of the five was closed. The first one names a known fault: some points close to the image border, including points
beside a crack or a jump, state an error bar that is too small.

Last checked on 25 Dec 2026 by an AI agent, on Windows with Python 3.12: the engine and the window install and start
as described here, and `k-dic analyse` ran on one synthetic image pair and gave a result at every point. That shows
that the commands work and says nothing about accuracy; the verification run is for that. `kdic_acquire` was not
installed or run, and no person has checked this.

## What is here

- `kdic/`: the K-DIC engine and its command line `k-dic` (distribution `pykdic`, import name `kdic`), the user
  manual (`kdic/docs/MANUAL.md`, with `CONVENTIONS.md` and `LOADS.md`) and a quick-start notebook (`kdic/examples/`).
- `kdic_gui/`: the desktop window (distribution `pykdic-gui`; PySide6).
- `kdic_acquire/`: the acquisition app for the lab's camera and data logger (distribution `kdic-acquire`); read the
  warning below before you use it.

The packages install from their folders with pip (Python 3.12 or later); none of them is on PyPI yet. The window needs
the engine from this repository, so name both folders in one command:

```
pip install ./kdic
pip install ./kdic ./kdic_gui
```

The first command installs the engine and its command line, the second one the engine and the window.
`pip install ./kdic_gui` alone ends with "No matching distribution found for pykdic". The window also starts without
`kdic_acquire`; its Acquire tab then says that no camera or data logger can be used.

Not here: the verification harness and its records, the test suites, the design records and the development
history; also the scripts of the Windows builds (`packaging/`, which `kdic/README.md` and `kdic_gui/README.md` name),
the wiring guide `validation/monitor_speckle/TIE_WIRING.md` (which `kdic_acquire` names),
the 15 figures in `docs/scientific_manual/` that 24 links of the manual point to, the training images that the
quick-start notebook reads (`training/`), and the window's help pages (its Help tab shows none, and
`kdic-gui --smoke` reports that).

## Warning: `kdic_acquire` moves hardware

`kdic_acquire` controls real equipment over USB. As shipped it may release the shutter of a Sony a7 II and write the
camera's settings (each setting the camera itself offers, each value read back), and it reads an NI USB-6212 data
logger. Use it only with equipment you are allowed to operate, and read `kdic_acquire/README.md` first. Its default
records folder is the lab PC's `F:\RESEARCH\raw_data`; set your own with `kdic-acquire root set <folder>`.

## How this preview differs from the lab build

- The lab build refuses a set of images held back for scoring K-DIC fairly. This preview does not include that
  list: `kdic/src/kdic/io/heldout_sha256.json` ships empty, so every image opens. Some texts in the code and in
  `kdic/CHANGELOG.md` still describe the lab build's refusal; they do not apply to this preview.
- The About window names this repository's issue page instead of an e-mail address.
- Some comments and docstrings lost the paths of internal work folders and the names of internal checking tools;
  apart from the About window's contact text above, no program line differs from the lab build.

## Licence

BSD-3-Clause; see `LICENSE`. The colour tables in `colormaps_data.py` are MIT-licensed (see `kdic/NOTICE`). The
runtime dependencies are installed separately and keep their own licences; see `kdic/NOTICE`.
