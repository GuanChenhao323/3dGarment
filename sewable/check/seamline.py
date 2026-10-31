"""Seam-line residual of a declared seam relation (D-025): the evaluation unit for census, taxonomy, SewCheck T2 and
the harvest's D-020 credibility test.

The seam is sewn at the short side after easing / gathering, and pygarment's own StitchingRule check divides each
edge by its ruffle coefficient before comparing, so the residual is measured on the seam line:

    plain   |La - Lb|
    ease    max(0, La / (1 + r_max) - Lb, Lb - La)      (a = the declared eased, long side)
    gather  |La / r - Lb|                               (a = the declared gathered side)

The core semantics are unchanged (gather is len(a) = r len(b), the solver drives it to RESIDUAL_TOL_MM); only the
unit in which a mismatch is graded moves to where the seam is sewn. The long-side form |La - r Lb| inflated gather
residuals by r (1.1-3x) relative to plain seams and to the 3 mm tolerance.
"""
from __future__ import annotations

from typing import Optional


def seam_line_residual(kind: str, la: float, lb: float, r: Optional[float] = None) -> float:
    """Residual (mm) on the seam line for kind 'seam_equal' | 'plain' | 'ease' (r = r_max) | 'gather' (r = ratio),
    with `la` the declared long / gathered side."""
    if kind in ("seam_equal", "plain"):
        return abs(la - lb)
    if kind == "ease":
        return max(0.0, la / (1.0 + float(r)) - lb, lb - la)
    if kind == "gather":
        return abs(la / float(r) - lb)
    raise ValueError(f"not a seam relation: {kind!r}")
