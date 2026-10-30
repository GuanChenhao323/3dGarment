"""R3 constraint solver: damped Gauss–Newton minimum-norm projection of a pattern onto its constraint graph.

    from sewable.solver import SOLVER_VERSION, SolverConfig, SolveResult, solve, residuals, jacobian

See docs/solver.md for the maths, convergence behaviour and limitations.
"""
from .engine import SOLVER_VERSION, SolverConfig, SolveResult  # noqa: F401
from .solve import solve, residuals, jacobian  # noqa: F401
from .variables import VarIndex, make_mirrored_panel  # noqa: F401

__all__ = ["SOLVER_VERSION", "SolverConfig", "SolveResult", "solve", "residuals", "jacobian", "VarIndex",
           "make_mirrored_panel"]
