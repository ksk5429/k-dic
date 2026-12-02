"""Per-point exit reasons and flags (ARCH 4.5; KR-024).

Provenance: written from KDIC_ARCHITECTURE.md 4.5 and KR-024 (specification level); no third-party code.
"""
from __future__ import annotations

import enum


class Status(enum.IntEnum):
    """Exit reason of one point (stored as int8; int16 in kdic-refresults/2). Only CONVERGED is a success."""

    CONVERGED = 0
    MAX_ITER = 1
    DIVERGED = 2
    FLAT = 3
    SINGULAR = 4
    DEGENERATE = 5
    OUT_OF_BOUNDS = 6
    REJECTED_NOISE = 7
    DISCONTINUITY = 8
    NAN_INPUT = 9
    NOT_REACHED = 10
    MASKED = 11


class Flag(enum.IntFlag):
    """Informational bits of one point (uint16); a flag never changes the status."""

    REDUCED_WINDOW = 1
    REDUCED_ORDER = 2
    RETRY_USED = 4
    GUIDE_FAR = 8
    SATURATED = 16
    LOW_ZNCC_INFO = 32
    RECOVERED = 64          # alive again after a frame that lost it (`core.recover`, D-166e)
    JUMP = 128                    # unit T8-DISC (D-167c): a level-1 test fired, the value kept (`Discontinuity.keep`)
    SEED_DOUBTFUL = 256           # unit T8-SEED (D-167b): grown from a doubtful seed (`core.seed_doubt`); MERGE3A's bit
    SPARSE_PATTERN = 512          # unit T8-SPARSE (ruling 263): robust profile, a subset with fewer than three pattern
                                  # features where the field bends inside it beyond its noise (a warning; `robust.marks`)
    ADAPTED_SUBSET = 1024        # units RQ5, RQ8: solved with a subset larger than the settings' size (recorded)
    KEPT_LOW_QUALITY = 2048       # units RQ5, RQ8: doubtful: kept although below the acceptance; sigma enlarged
    HIGH_UNCERTAINTY = 4096       # unit FIX-SEED (ruling 240 D3): robust profile, 3 x stated sigma >= 0.5 px (a warning)
    REBUILT_CHANNELS = 8192       # unit X1-CHAN: the subset holds a superpixel whose grey was rebuilt from fewer
                                  # photosites (an option, off in every profile); MERGE3B's bit (128 is JUMP's)
    OCCLUDED = 16384              # unit T9-OCCL-F (lead ruling 282 (b)): robust profile, a lost subset solved again
                                  # without the pixels that did not show the specimen (something in front of it, or a
                                  # local change of light: flag_words' sentence, lead ruling 283 (b) Q5;
                                  # `core.foreign_pixels`); a warning, never SATURATED (glare)
    OFF_CENTRE_WINDOW = 32768     # unit T9-PLSWARN (D-199c, lead ruling 297 (e)): a PLS1 strain value whose window's
                                  # used nodes are not centred on its node (`metrology.strain`); a warning set beside
                                  # REDUCED_WINDOW on the strain's own flags, never on a displacement; uint16 now full


# Flag bits whose points enter no strain window (`metrology.strain.strain_points`; plan S8/S9 section 1, contract
# rule 3). Under D-81a a subset that straddles a discontinuity gets status DISCONTINUITY, which the status test
# already excludes, so S7b sets no bit here (STAGE_B_SEAMS F16). KEPT_LOW_QUALITY (TRAIN8, D-166e): a doubtful point
# keeps its displacement with its mark and enlarged sigma, and enters no strict strain window (review RQ5R, B1).
# JUMP (T8-DISC, D-167c): under `Discontinuity.keep` a flagged point keeps its value and status CONVERGED (KR-024
# gives a value to no other status) with Flag.JUMP, which keeps it out of strain here. SEED_DOUBTFUL (T8-SEED; unit
# MERGE3A: one reader-facing doubt with KEPT_LOW_QUALITY, the lead's note of 13 Nov 2026 04:59) as KEPT_LOW_QUALITY:
# out of a strict strain window, a down-weighted doubt bit of the robust fields (`post.quality`). No strict-profile
# run sets any of the three bits (unit MERGE3A: the lanes' sets OR-merged).
STRAIN_EXCLUDED_FLAGS = Flag.KEPT_LOW_QUALITY | Flag.JUMP | Flag.SEED_DOUBTFUL
# Flag bits a chained point keeps for the rest of its chain (`core.reference.chain_marks`, called by
# `core.frame_loop` at every chained frame under every profile): its total holds the marked increment at every later
# frame, so nothing doubtful is reported unmarked; a re-acquisition against frame 0 starts a clean chain (a point the
# level-1 tests flagged earlier is marked Flag.JUMP again there: a crack does not heal, `core.recover.frame`). The one
# place for the doubt bits of other units: T8-DISC's JUMP, RQ5's KEPT_LOW_QUALITY and T8-SEED's SEED_DOUBTFUL (unit
# MERGE3A, the lead's answer of 12 Nov 2026 09:33; it replaces T8-SEED's own carry of its one bit, seed_doubt.inherit).
# OCCLUDED (T9-OCCL-F, lead ruling 282 (b)): a total composed from a value solved without the covered pixels.
CHAIN_FLAGS = Flag.JUMP | Flag.KEPT_LOW_QUALITY | Flag.SEED_DOUBTFUL | Flag.OCCLUDED
# The register's two kinds of bit (ruling 240 D3; the lead's lists of 12 Nov 2026 and the note of 13 Nov 2026 04:59,
# which the benchmark's badimage/marks.py names too): a WARNING mark says the value may be off by more than its look
# suggests (D-167e); an INFORMATION bit says how it was solved. Every bit is one of the two. The ONE place the robust
# modules read their doubt from (`robust.neighbours.doubtful`: not a trusted neighbour, and a re-solve started from
# it carries its sigma; unit SIGMA, review MERGE3R W1), so a warning bit added here is doubt there too.
WARNING_FLAGS = (Flag.SATURATED | Flag.KEPT_LOW_QUALITY | Flag.SEED_DOUBTFUL | Flag.RECOVERED | Flag.HIGH_UNCERTAINTY
                 | Flag.JUMP | Flag.SPARSE_PATTERN | Flag.OCCLUDED | Flag.OFF_CENTRE_WINDOW)
INFORMATION_FLAGS = (Flag.REDUCED_WINDOW | Flag.REDUCED_ORDER | Flag.RETRY_USED | Flag.GUIDE_FAR | Flag.LOW_ZNCC_INFO
                     | Flag.ADAPTED_SUBSET | Flag.REBUILT_CHANNELS)


def status_codes() -> dict[str, str]:
    """The `meta.status_codes` map of kdic-refresults/2: code (as text) -> name."""
    return {str(int(s)): s.name for s in Status}


def flag_bits() -> dict[str, str]:
    """The `meta.flag_bits` map of kdic-refresults/2: bit index (as text) -> name; RETRY_USED = 4 is bit "2"."""
    return {str(int(f).bit_length() - 1): f.name for f in Flag}
