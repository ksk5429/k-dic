"""K-DIC's canonical equivalent-kernel theory (ARCH 3 `theory/`; KR-074, KR-083, KR-133; plan S5 track A).

Provenance: written clean-room from the primary equations: R22 Eq. 6 and Appendix (R22:1068-1119, the
converged subset value is the least-squares projection of the true field on the shape functions, which is the
Savitzky-Golay filter), NSF section 2 C1 (K0 = e0^T (Phi^T W Phi)^-1 Phi^T W, noise sigma_d ||K||_2), KR-074
(strain transfer), validation/METRIC_DEFINITIONS.md v2 F1-F2 (l10%, the fit domain L_fit) and DATASETS.md
C27-C28 (the Star fields). No oracle was opened.

- `windows`: the four weighting windows;
- `kernels`: K0, K_y, K_x for total-degree bases of orders 1-6 (5 and 6 for analysis), the strain operators
  WG, CD, PLS1, PLS3 as effective kernels, and the noise covariance K*K;
- `transfer`: transfer along the axis and the diagonal, the exact l10%, the Star theory cut and the F1
  12th-order l10% with the L_fit rule.
"""
from __future__ import annotations
