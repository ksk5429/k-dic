# K-DIC

K-DIC is a 2D subset digital image correlation (DIC) program in Python, written to be verified following the
iDICs Good Practices Guide, 2nd edition, section 6.2.1 Note 1, and to report every GPG analysis parameter
(Tables 6.1 and 6.2), the noise floor with the same settings and the bias of the quantities of interest with
every result.

- Distribution: `pykdic` (the name `k-dic` is refused by PyPI's similarity rule, D-36); import name: `kdic`; command: `k-dic` (alias `kdic`).
- Install: `pykdic` is not on PyPI yet (the upload is planned for plan step S14, after the release's exit
  criteria), so `pip install pykdic` finds no K-DIC package today. Install it from the top folder of the source
  tree with `pip install -e ./kdic` (`pip install -e "./kdic[figures]"` for `k-dic figures`), or use the k-dic.exe
  desktop application of the Lab Release (see `packaging/README.md` in the source tree).
- Licence: BSD-3-Clause, copyright Kyeong-Sun Kim (see `LICENSE` and `NOTICE`).
- Status: `0.1.0.dev1`, K-DIC Lab Release 1.0 (label "Lab Release: formal verification in progress"), a
  development build before the verified 0.1.0 (D-65b). It holds the data model, the result schema
  `kdic-refresults/2`, provenance, the GPG table emitters, the image readers (TIFF, PNG, BMP, JPEG and the other
  OpenCV formats, and the a7 II's RAW (ARW) files, which are read only when the optional `rawpy` package is
  installed: it is not a declared extra of `pykdic`, but the k-dic.exe bundle holds rawpy 0.27.1), strain (WG, CD
  and PLS) and the user's own noise floor from static images, and these commands among the 22 that `k-dic --help` lists:
  - `k-dic advise` (`kdic.advise`): noise, l10%, MEI and VSG predicted from the equivalent-kernel theory, and a
    recommended subset size;
  - `k-dic analyse` (`kdic.analyse`): the full-field engine (seeding, guide, dense points; single or incremental
    reference);
  - `k-dic export` (`kdic.export_result`, `kdic.load_result`): a run's result as CSV, NPZ (`kdic-refresults/2`) or
    HDF5;
  - `k-dic figures` (`kdic.make_figures`): maps, line cuts and the noise floor of a complete run folder; it needs
    the `figures` extra (`pykdic[figures]`, matplotlib) and refuses with "figures dependency" without it;
  - `k-dic preprocess` (`kdic.PreprocessConfig`, `kdic.preprocess_series` and others): checks a preprocessing
    file (TOML or JSON) against images, prints the operations and writes the preprocess record;
  - `k-dic report` (`kdic.report_run`): the label line, GPG Tables 6.1 and 6.2, the valid points of each image, the
    preprocessing, the scope guard and the citation for a run folder;
  - `k-dic solve-points` (`kdic.solve_points`): the subset solver (IC-GN or FA-GN) at given points, with exit
    reasons, noise-referenced acceptance and predicted sigma (IC-GN; withheld for FA-GN);
  - `k-dic verify show` (`kdic.verify_show`): the verification record this build cites. There is none yet: it
    prints "no verification record: development build".

  The Analyse tab of k-dic.exe calls the engine through further names of `kdic.api` (lane INT-R4): `open_series`,
  `preview_points`, `advisor_noise`, `StrainSpec`, `check_run`, `run_analysis`, `strain`, `noise_floor`, `replay_run`,
  `release_info`, `Refusal`, `SeriesRefused`, `RunRefused`, `RefusedError` and `STATUS_NAMES`.

## Name collision

The unrelated PyPI package `kdic` installs a module `kDic`, which merges with `kdic` on a case-insensitive file
system such as NTFS. Do not install both in one environment; `k-dic verify show` reports the collision.

## Conventions

0-based pixel indices with (0, 0) at the centre of the top-left pixel, x = column (right), y = row (down),
pixels; total Lagrangian displacement from image 0 on the reference points; gradients du_i/dX_j in the
reference frame; shear as the tensor component.
