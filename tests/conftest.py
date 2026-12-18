"""Keep SciPy's process-wide HiGHS thread pool independent of test order."""

import warnings

import pytest


@pytest.fixture(scope="session", autouse=True)
def initialize_highs():
    # An LP with the default thread count can otherwise prevent later MILPs
    # from starting with the single thread required by the research scripts.
    from scipy.optimize import linprog

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Unrecognized options detected.*threads.*"
        )
        result = linprog([1.0], bounds=[(0, 1)], method="highs", options={"threads": 1})
    assert result.success, result.message
