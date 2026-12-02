"""Principal values and directions, von Mises, Tresca and the polar rotation from one strain tensor (KR-072; D-81l;
plan S8 track B, B1).

Provenance: written by the S8 track B builder from KR-072 (principal values, directions, von Mises and Tresca from
the same tensor; rotation from the polar decomposition), D-81l (2D equivalent strains under plane
incompressibility) and the convention block (`kdic.conventions`: angles positive from +x towards +y); textbook
continuum mechanics only, no oracle or third-party code.

- e1 >= e2 are the in-plane principal values of the tensor (exx, eyy, exy) of the field's own measure (tensor
  shear); `angle_deg` is the direction of e1, 0.5 atan2(2 exy, exx - eyy), in (-90, 90].
- e3 = -(e1 + e2) (plane incompressibility, D-81l); von Mises e_vm = (2/sqrt(3)) sqrt(e1^2 + e1 e2 + e2^2); Tresca
  the largest difference of e1, e2, e3 (the maximum engineering shear; tensor shear is half of it).
- rotation_deg: the angle of R in F = R U, atan2(F21 - F12, F11 + F22), from the gradients (F = I + H), in degrees.
Engineering shear 2 exy is given only by `engineering_shear`, labelled.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ASSUMPTION = "e3 = -(e1 + e2) (plane incompressibility; D-81l)"
_NOTE = {"von_mises": "e_vm = (2/sqrt(3)) sqrt(e1^2 + e1 e2 + e2^2)",
         "tresca": "largest difference of e1, e2, e3 (maximum engineering shear; tensor shear is half of it)",
         "rotation": "polar decomposition F = R U, degrees, positive from +x towards +y",
         "angle": "direction of e1, degrees, positive from +x towards +y"}


def _ro(a) -> np.ndarray:
    a = np.array(a, dtype=float, copy=True)
    a.setflags(write=False)
    return a


@dataclass(frozen=True, eq=False)
class DerivedStrain:
    """Derived quantities of one strain field (arrays of the field's shape, NaN where it has no strain)."""

    measure: str
    assumption: str
    e1: np.ndarray
    e2: np.ndarray
    e3: np.ndarray
    angle_deg: np.ndarray
    von_mises: np.ndarray
    tresca: np.ndarray
    rotation_deg: np.ndarray
    labels: dict


def _tensor(field):
    st = getattr(field, "strain", field)              # a StrainField or a StrainResult
    return st, tuple(np.asarray(getattr(st, k), dtype=float) for k in ("exx", "eyy", "exy"))


def derived(field, *, assumption) -> DerivedStrain:
    """A DerivedStrain; `assumption` is the printed out-of-plane rule (D-81l: e3 = -(e1 + e2))."""
    if assumption != ASSUMPTION:
        raise ValueError(f"the out-of-plane assumption {assumption!r} is not built; K-DIC derives 2D equivalent "
                         f"strains under {ASSUMPTION!r} only. Fix: pass kdic.post.measures.ASSUMPTION")
    st, (exx, eyy, exy) = _tensor(field)
    mean, rad = (exx + eyy) / 2, np.hypot((exx - eyy) / 2, exy)
    e1, e2 = mean + rad, mean - rad
    e3 = -(e1 + e2)
    vm = 2 / np.sqrt(3) * np.sqrt(e1 * e1 + e1 * e2 + e2 * e2)
    tresca = np.maximum(np.maximum(np.abs(e1 - e2), np.abs(e2 - e3)), np.abs(e1 - e3))
    angle = np.degrees(0.5 * np.arctan2(2 * exy, exx - eyy))
    ux, uy, vx, vy = (np.asarray(getattr(st, k), dtype=float) for k in ("dudx", "dudy", "dvdx", "dvdy"))
    rotation = np.degrees(np.arctan2(vx - uy, 2 + ux + vy))
    labels = {"measure": f"{st.measure} strain (tensor shear), principal values from the same tensor (KR-072)",
              "assumption": ASSUMPTION, **_NOTE}
    return DerivedStrain(st.measure, ASSUMPTION, _ro(e1), _ro(e2), _ro(e3), _ro(angle), _ro(vm), _ro(tresca),
                         _ro(rotation), labels)


def engineering_shear(field) -> tuple[np.ndarray, str]:
    """Engineering shear gamma_xy = 2 exy of the field's measure, on request only, with its label (KR-072)."""
    st, (_, _, exy) = _tensor(field)
    return _ro(2 * exy), f"engineering shear gamma_xy = 2 exy of the {st.measure} tensor (tensor shear is exy)"
