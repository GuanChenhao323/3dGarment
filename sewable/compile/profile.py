"""CompileProfile: every number the compiler writes that is not in the pattern or its constraint graph.

All values are industry defaults, NOT ground truth. Anything taken from here and written to an output
carries provenance 'configured' (CONVENTIONS.md §8.2). Sources for the defaults: docs/compile.md.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

# Allowance by edge role, mm. Fine roles come from panel.meta['edge_roles'] or profile.role_overrides;
# the coarse core roles (seam / hem / opening / fold / dart_leg / unknown) map onto the same table.
DEFAULT_ALLOWANCE_MM: Dict[str, float] = {
    "neckline": 6.0, "opening": 6.0, "facing": 6.0,
    "seam": 10.0, "armhole": 10.0, "waist": 10.0, "princess": 10.0, "dart_leg": 10.0, "unknown": 10.0,
    "shoulder": 13.0, "side": 13.0, "inseam": 13.0, "center_back": 13.0,
    "hem": 30.0,
    "fold": 0.0,
}

# Corner rule per role pair (order-free, '|' joined, sorted). Lookup order: exact pair, then
# '<role>|*' wildcards (fold first, then hem), then `corner_default`.
DEFAULT_CORNER_RULES: Dict[str, str] = {
    "fold|*": "intersect",       # the cut line continues along the fold line
    "hem|*": "mirror_fold",      # allowance at the hem end mirrored about the hem fold (turn-up fits)
}

CORNER_RULES = ("mitre", "intersect", "mirror_fold", "square")
NOTCH_SHAPES = ("slit", "V")
ROTATION_MODES = ("two_way", "one_way")


@dataclass
class CompileProfile:
    # ---- allowance ------------------------------------------------------------------------------
    allowance_mm: Dict[str, float] = field(default_factory=lambda: dict(DEFAULT_ALLOWANCE_MM))
    hem_range_mm: Tuple[float, float] = (25.0, 40.0)
    role_overrides: Dict[str, str] = field(default_factory=dict)       # "panel:edge" -> fine role
    use_pattern_sa: bool = True                                         # Panel.sa_mm wins when set
    # ---- corners --------------------------------------------------------------------------------
    corner_rules: Dict[str, str] = field(default_factory=lambda: dict(DEFAULT_CORNER_RULES))
    corner_default: str = "mitre"
    miter_limit: float = 2.4                                            # x max(width), Seamly2D ByLength
    intersect_cap: float = 10.0                                         # x max(width), safety cap for 'intersect'
    # ---- notches --------------------------------------------------------------------------------
    notch_first_mm: float = 250.0                                       # first notch ~25 cm from seam start
    notch_first_frac_max: float = 0.4                                   # on short seams: first notch at <= 0.4 L
    notch_max_spacing_mm: float = 600.0                                 # spacing <= 60 cm
    notch_min_seam_mm: float = 60.0                                     # no notch on seams shorter than this
    notch_sym_tol_mm: float = 15.0                                      # "never symmetric" tolerance
    notch_shape: str = "slit"                                           # slit | V (width = 2 * depth)
    notch_depth_mm: float = 4.0
    notch_layer: int = 4                                                # 4, or typed 80-83
    # ---- curves and cutter ----------------------------------------------------------------------
    quality_mode: str = "legacy"  # legacy | chord (bounded error) | strict (also >=3mm)
    chord_tol_mm: float = 0.1
    cutter_spacing_mm: float = 3.0
    emit_turn_points: bool = True
    emit_curve_points: bool = True
    drill_setback_mm: float = 10.0                                      # dart apex drill hole set-back
    # ---- symmetry -------------------------------------------------------------------------------
    merge_mirrored: bool = False                                        # merge abutting mirror halves on fold
    merge_residual_mm: float = 1.0
    # ---- output ---------------------------------------------------------------------------------
    units: str = "METRIC"                                               # METRIC (mm, 2 dp) | ENGLISH (in, 4 dp)
    rotation_mode: str = "two_way"                                      # 0/180 allowed (two_way) | 0 only
    default_grain_dir: Tuple[float, float] = (0.0, 1.0)
    grain_length_frac: float = 0.6
    style_name: str = "sewable"
    author: str = "sewable"
    sample_size: str = "M"
    grade_rule_table: str = "NONE"
    astm_version: str = "1.0"
    material: str = "SHELL"
    tilt: str = "0"
    creation_datetime: Optional[str] = None                             # "YYYY-MM-DD HH:MM:SS"; None = now
    max_piece_name: int = 20                                            # Gerber limit

    # ---------------------------------------------------------------------------------------------
    def validate(self) -> None:
        if self.quality_mode not in ("legacy", "chord", "strict"):
            raise ValueError("unknown quality_mode")
        if self.chord_tol_mm <= 0 or self.cutter_spacing_mm <= 0:
            raise ValueError("curve tolerance and spacing must be positive")
        if self.units not in ("METRIC", "ENGLISH"):
            raise ValueError(f"units must be METRIC or ENGLISH, got {self.units}")
        if self.notch_shape not in NOTCH_SHAPES:
            raise ValueError(f"notch_shape must be one of {NOTCH_SHAPES}")
        if self.notch_layer not in (4, 80, 81, 82, 83):
            raise ValueError("notch_layer must be 4 or 80-83")
        if self.rotation_mode not in ROTATION_MODES:
            raise ValueError(f"rotation_mode must be one of {ROTATION_MODES}")
        lo, hi = self.hem_range_mm
        if not (lo <= self.allowance_mm.get("hem", lo) <= hi):
            raise ValueError(f"hem allowance {self.allowance_mm.get('hem')} outside {self.hem_range_mm}")
        for k, v in list(self.corner_rules.items()) + [("default", self.corner_default)]:
            if v not in CORNER_RULES:
                raise ValueError(f"corner rule {k}: {v} not in {CORNER_RULES}")
        if self.miter_limit < 1.0:
            raise ValueError("miter_limit must be >= 1")
        if self.notch_max_spacing_mm <= 0 or self.notch_first_mm <= 0:
            raise ValueError("notch spacing values must be positive")

    @property
    def decimals(self) -> int:
        return 2 if self.units == "METRIC" else 4

    @property
    def unit_scale(self) -> float:
        """mm -> output unit."""
        return 1.0 if self.units == "METRIC" else 1.0 / 25.4

    @property
    def notch_width_mm(self) -> float:
        return 2.0 * self.notch_depth_mm if self.notch_shape == "V" else 0.0

    def rotation_text(self) -> str:
        return "180" if self.rotation_mode == "two_way" else "0"

    def allowed_rotations(self) -> Tuple[int, ...]:
        return (0, 180) if self.rotation_mode == "two_way" else (0,)

    def allowance_for(self, role: str) -> float:
        if role in self.allowance_mm:
            return float(self.allowance_mm[role])
        return float(self.allowance_mm.get("unknown", 10.0))

    def corner_rule(self, role_in: str, role_out: str) -> str:
        key = "|".join(sorted((role_in, role_out)))
        if key in self.corner_rules:
            return self.corner_rules[key]
        for r in ("fold", "hem"):
            if r in (role_in, role_out) and f"{r}|*" in self.corner_rules:
                return self.corner_rules[f"{r}|*"]
        return self.corner_default

    # ---------------------------------------------------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        d = dataclasses.asdict(self)
        d["hem_range_mm"] = list(self.hem_range_mm)
        d["default_grain_dir"] = list(self.default_grain_dir)
        return d

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "CompileProfile":
        names = {f.name for f in dataclasses.fields(CompileProfile)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"unknown CompileProfile keys: {sorted(unknown)}")
        kw = dict(d)
        if "allowance_mm" in kw:  # partial tables extend the defaults
            kw["allowance_mm"] = {**DEFAULT_ALLOWANCE_MM, **{k: float(v) for k, v in kw["allowance_mm"].items()}}
        if "corner_rules" in kw:
            kw["corner_rules"] = {**DEFAULT_CORNER_RULES, **kw["corner_rules"]}
        for k in ("hem_range_mm", "default_grain_dir"):
            if k in kw:
                kw[k] = tuple(float(x) for x in kw[k])
        p = CompileProfile(**kw)
        p.validate()
        return p

    @staticmethod
    def from_yaml(path: Union[str, Path]) -> "CompileProfile":
        import yaml  # pyyaml is a core dependency
        d = yaml.safe_load(Path(path).read_text()) or {}
        d = d.get("compile", d)
        return CompileProfile.from_dict(d)
