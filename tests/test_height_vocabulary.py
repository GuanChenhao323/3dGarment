import math

import numpy as np
from decode_boundary_bundles import Decoder

from experiments.structure import height_vocabulary as study


def test_parallel_assignment_and_loop():
    a = ("gather", True, 1.3, 100.0)
    b = ("gather", False, 1.3, 100.0)
    c = ("gather", True, 1.5, 100.0)
    assert study.matches([a, b], [b, a], False, 4)
    assert not study.matches([a, a], [a, b], False, 4)
    assert study.matches([a], [b], True, 4)
    assert not study.matches([c], [a], False, 4)
    assert study.matches([c], [a], False, 3)


def test_exact_ports():
    x = frozenset([0])
    y = frozenset([1])

    def trial(port, slot, cap):
        masks = {1: [("A", x | y, 0, 4)], 2: [("B", x, 1, 4)], 3: [(slot, x, 2, 4)]}
        links = {(1, 2): [("A", "B", x, x, 3, 0)], (1, 3): [("A", slot, port, x, 4, 0)]}
        return study.solve(masks, links, cap)[0]

    assert trial(y, "C", 12) == 1
    assert trial(x, "C", 12) == 0
    assert trial(y, "B", 12) == 0
    assert trial(y, "C", 11) == 0


def test_frozen_reader_and_reversed_open():
    decoder = Decoder(
        [("a",), ("b",), ("a", "b")],
        [[(), (1, 0, 0)], [(), (1, 0, 0)], [(), ((0, 0, 2),)]],
    )
    lib = study.Bank(decoder, [[]] * 5 + [[([0], [0.0], 5), ([3], [math.log(1.3)], 1)]])
    z = np.arange(7, dtype=float)
    picks = lib.choices(z)
    for donor in ("A", "B"):
        truth = {(("A", 0), ("B", 0)): ("gather", (donor, 0), 1.3, 100.0)}
        assert study.solve(*lib.domains(truth, picks, "mode"))[0] == 0
        state, panels, joins = study.solve(*lib.domains(truth, picks, "image"))
        assert state == 1
        result = lib.compile(truth, z, "image", panels, joins)
        assert result["mapping"]["b"] == donor


def test_loop_double_degree():
    dec = Decoder([("a",), ("a", "a")], [[(), (1, 0, 1)], [(), ((0, 2, 0),)]])
    lib = study.Bank(dec, [[], [], [], [([0], [0.0], 1)]])
    z = np.zeros(4)
    truth = {(("A", 1), ("A", 2)): ("seam_equal", ("A", 2), None, 100.0)}
    state, m, j = study.solve(*lib.domains(truth, lib.choices(z), "any"))
    assert state == 1
    assert lib.compile(truth, z, "any", m, j)["mapping"] == {"a": "A"}
