"""Compiler: production geometry (allowance, corners, notches, grain, fold) and ASTM D6673 DXF I/O.

Public API (docs/INTERFACES.md "compile"):
    COMPILE_VERSION, CompileProfile, CompiledPattern, compile_pattern, write_dxf, read_dxf, roundtrip
    sewable.compile.nesting.nest_strip  (marker utilisation diagnostic)
"""
from . import geom  # noqa: F401  (imported first: SewCheck reuses it)
from .profile import CompileProfile, DEFAULT_ALLOWANCE_MM  # noqa: F401
from .compiler import (COMPILE_VERSION, CompiledPattern, CompiledPiece, Field, Notch, compile_pattern,  # noqa: F401
                       notch_positions)
from .dxf import write_dxf, read_dxf, roundtrip, compare_compiled  # noqa: F401

__all__ = ["COMPILE_VERSION", "CompileProfile", "CompiledPattern", "compile_pattern", "write_dxf", "read_dxf", "roundtrip"]
