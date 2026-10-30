"""D1–D5 pipeline: 2D pattern pieces -> parse -> mesh (CDT + seam correspondence) -> initial placement ->
XPBD drape (NVIDIA Warp kernels, numpy reference) -> viewer + report.

Official title: "Automated 3D Garment Simulation Pipeline from 2D Pattern Pieces using XPBD".
See docs/pipeline.md for algorithms, constraint formulas and the backend parity plan.

Public API (docs/INTERFACES.md, section "pipeline")::

    from sewable.pipeline.parse import load_any                      # D1
    from sewable.pipeline.mesh import mesh_pattern, GarmentMesh      # D2
    from sewable.pipeline.body import BodyModel, procedural_body, load_obj_body
    from sewable.pipeline.place import initial_placement             # D2
    from sewable.pipeline.xpbd import XPBDConfig, simulate, SimResult  # D3
    from sewable.pipeline.viewer import write_html_viewer, write_panel_png  # D4
    from sewable.pipeline.report import write_report                 # D5

Submodules are imported lazily so that `import sewable.pipeline` stays cheap.
"""
from __future__ import annotations

PIPELINE_VERSION = "0.1.0"

__all__ = ["PIPELINE_VERSION", "load_any", "mesh_pattern", "GarmentMesh", "BodyModel", "procedural_body",
           "load_obj_body", "initial_placement", "XPBDConfig", "simulate", "SimResult", "write_html_viewer",
           "write_panel_png", "write_report"]

_LAZY = {
    "load_any": "parse", "mesh_pattern": "mesh", "GarmentMesh": "mesh", "BodyModel": "body",
    "procedural_body": "body", "load_obj_body": "body", "initial_placement": "place", "XPBDConfig": "xpbd",
    "simulate": "xpbd", "SimResult": "xpbd", "write_html_viewer": "viewer", "write_panel_png": "viewer",
    "write_report": "report",
}


def __getattr__(name):  # PEP 562 lazy attribute access
    if name in _LAZY:
        import importlib
        mod = importlib.import_module(f"{__name__}.{_LAZY[name]}")
        return getattr(mod, name)
    raise AttributeError(name)
