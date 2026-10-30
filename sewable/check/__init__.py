"""SewCheck: deterministic layered checks T0-T5 (+T2g) with a CONVENTIONS §5 report.

Public API (docs/INTERFACES.md "check"):
    CheckConfig, Report, Item, check_pattern
    sewable.check.audit.reparse_dxf / compare_roundtrip   (independent DXF re-parser)
"""
from .report import Item, Report, LEVELS  # noqa: F401
from .config import CheckConfig  # noqa: F401
from .runner import check_pattern, CHECK_VERSION  # noqa: F401
from .t2_seams import resolve_intent, seam_table  # noqa: F401

__all__ = ["CheckConfig", "Report", "Item", "check_pattern"]
