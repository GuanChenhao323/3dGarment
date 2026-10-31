"""CheckConfig: every SewCheck threshold (defaults per CONVENTIONS.md §4, sources in docs/check.md)."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

from ..core.constraints import EASE_STRICT, GATHER_MIN


@dataclass
class CheckConfig:
    # ---- T1 cut geometry -------------------------------------------------------------------------
    closure_tol_mm: float = 0.1               # coincident vertices / edge endpoints
    min_edge_len_mm: float = 1.0
    min_vertex_spacing_mm: float = 3.0        # Gerber cutter point spacing
    spike_angle_deg: float = 20.0             # interior angle below -> fail
    lift_plunge_angle_deg: float = 45.0       # interior angle at most -> warn
    min_panel_area_mm2: float = 400.0
    min_feature_width_mm: float = 10.0        # sliver warning
    degenerate_ctrl_mm: float = 0.5
    flatten_tol_mm: float = 0.1
    max_extent_mm: float = 5000.0             # unit plausibility (CONVENTIONS §1, D-018: real tiers reach 3.2 m)
    min_extent_mm: float = 20.0
    # ---- T2 seams --------------------------------------------------------------------------------
    plain_pass_mm: float = 1.0
    plain_warn_mm: float = 3.0                # CLO "Check Sewing Length" default
    ease_strict_ratio: float = EASE_STRICT    # 3 % industry sleeve-cap ease
    ease_loose_ratio: float = 0.08            # textbook upper range
    ease_policy: str = "declared"             # declared: bound = declared r_max | strict | loose
    gather_min_ratio: float = GATHER_MIN      # gather means >= 10 % extra
    gather_ratio_tol: float = 0.02            # |measured r - declared r| pass
    gather_ratio_warn: float = 0.05           # |measured r - declared r| warn (gather_policy 'ratio')
    gather_policy: str = "mm"                 # D-024: mm = grade |La - r Lb| like plain seams | ratio (old grading)
    dart_leg_pass_mm: float = 1.0
    dart_leg_warn_mm: float = 3.0
    corner_tol_mm: float = 0.5
    mirror_pass_mm: float = 1.0
    mirror_warn_mm: float = 3.0
    # ---- T2g grain / fold ------------------------------------------------------------------------
    grain_policy: str = "lenient"             # strict: missing grain = fail | lenient: warn | off
    grain_angle_tol_deg: float = 1.0
    fold_straight_tol_mm: float = 0.5
    # ---- T3 export -------------------------------------------------------------------------------
    roundtrip_tol_mm: float = 0.5
    notch_on_boundary_mm: float = 0.1
    notch_off_boundary_fail_mm: float = 0.5
    max_piece_name: int = 20
    required_style_keys: Tuple[str, ...] = ("Style Name", "Creation Date", "Creation Time", "Author", "Sample Size",
                                            "Grade Rule Table", "Units", "ASTM/D13 Proposal 1 Version",
                                            "Curve Tolerance")
    required_piece_keys: Tuple[str, ...] = ("Piece Name", "Quantity", "Rotation", "Flip", "Tilt", "Fold", "Material")
    run_audit: bool = True                    # independent re-parser (check.audit) in addition to compile.read_dxf
    # ---- T4 marker -------------------------------------------------------------------------------
    run_nesting: bool = True
    fabric_width_mm: float = 1500.0
    nest_gap_mm: float = 3.0
    nest_res_mm: float = 5.0
    nest_engine: str = "auto"
    # ---- T5 simulation (uncalibrated until E4) ----------------------------------------------------
    sim_require_static: bool = True
    sim_max_penetrations: int = 0             # warn above
    sim_fail_penetrations: int = 50           # fail above
    sim_max_penetration_ratio: Optional[float] = 0.01   # fail when penetrating vertices / n_vertices above
    sim_seam_pass_mm: float = 3.0
    sim_seam_fail_mm: float = 10.0

    def validate(self) -> None:
        if self.grain_policy not in ("strict", "lenient", "off"):
            raise ValueError("grain_policy must be strict | lenient | off")
        if self.ease_policy not in ("declared", "strict", "loose"):
            raise ValueError("ease_policy must be declared | strict | loose")
        if not self.plain_pass_mm <= self.plain_warn_mm:
            raise ValueError("plain_pass_mm must be <= plain_warn_mm")

    def to_dict(self) -> Dict[str, Any]:
        d = dataclasses.asdict(self)
        d["required_style_keys"] = list(self.required_style_keys)
        d["required_piece_keys"] = list(self.required_piece_keys)
        return d

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "CheckConfig":
        names = {f.name for f in dataclasses.fields(CheckConfig)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"unknown CheckConfig keys: {sorted(unknown)}")
        kw = dict(d)
        for k in ("required_style_keys", "required_piece_keys"):
            if k in kw:
                kw[k] = tuple(kw[k])
        c = CheckConfig(**kw)
        c.validate()
        return c

    @staticmethod
    def from_yaml(path: Union[str, Path]) -> "CheckConfig":
        import yaml
        d = yaml.safe_load(Path(path).read_text()) or {}
        return CheckConfig.from_dict(d.get("check", d))
