import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from draw_design_scalar import common, plans


def test_common():
    assert common([]) == 1.1
    assert common([1.455, 1.42, 1.459]) == 1.46
    assert common([2.0, 1.72]) == 1.72
    with pytest.raises(ValueError):
        common([1.0])


def test_timing_and_matched_control():
    s = [[["a", i], ["b", i], 1] for i in range(4)]
    base = [["gather", 0, 1.5], ["gather", 1, 1.3], 0, ["gather", 1, 1.5]]
    truth = [["gather", ["a", i], ["b", i], 1.4321] for i in range(3)]
    a = plans(s, base, truth, 1.43, 1.67)
    assert a["original"] == (base, base)
    assert a["both"][0] == a["both"][1] == a["before"][0] == a["after"][1]
    assert a["before"][1] == a["after"][0] == base
    assert a["address"][0][0][2] == 1.4321
    assert a["address"][0][1:] == base[1:]
    assert a["pooled"][0][1][2] == 1.5
    for k, num in (("both", 1.43), ("constant", 1.1), ("shift", 1.67)):
        for x in a[k]:
            assert x[1] == ["gather", 1, num] and x[2] == 0
