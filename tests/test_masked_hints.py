import itertools

import numpy as np
from audit_masked_hints import MODES, Restrictions, solve
from audit_ordered_instructions import annotated, match, rings
from audit_realized_graphs import named
from boundary_bundles import compile_actions
from plan_typed_links import attach

from tests.test_ordered_dictionary import library, target


def exhaustive(lib):
    d = lib.dec
    idx = [
        range(lib.offsets[g], lib.offsets[h]) for g, h in itertools.pairwise(d.offsets)
    ]
    for row in itertools.product(*idx):
        cols = np.searchsorted(lib.offsets, row, side="right") - 1
        picks = (cols - d.offsets[:-1]).tolist()
        opts = {k: v[j] for k, v, j in zip(d.keys, d.vocab, picks, strict=True)}
        try:
            actions = compile_actions(opts)
        except ValueError:
            continue
        scores = np.zeros(lib.offsets[-1])
        scores[list(row)] = 1
        v = attach(d, {"actions": actions, "picks": picks}, lib.bank, scores)
        yield row, cols, rings(annotated(named(v), ops=v["operations"]), True)


def test_forced_hints_match_direct_enumeration():
    lib = library()
    rows = list(exhaustive(lib))
    assert len(rows) > 3
    for t in (
        target(),
        target(isolated=True, loop=True, rotation=1, rename=True),
        target(reverse=True),
    ):
        cases = [
            (labels, cols, match(graph, rings(t, True))) for labels, cols, graph in rows
        ]
        for raw in (
            [-1] * 5,
            *(
                [*([-1] * i), h, *([-1] * (4 - i))]
                for i, (a, b) in enumerate(itertools.pairwise(lib.dec.offsets))
                for h in range(lib.offsets[a], lib.offsets[b])
            ),
            *(list(r[0]) for r in cases),
        ):
            for mode in MODES:
                best = 0
                for labels, cols, stage in cases:
                    for i, h in enumerate(raw):
                        if h < 0 or mode == "free":
                            continue
                        entry = np.searchsorted(lib.offsets, h, side="right") - 1
                        if mode == "empty" and entry != lib.dec.offsets[i]:
                            continue
                        if cols[i] != entry or (mode == "typed" and labels[i] != h):
                            break
                    else:
                        best = max(best, stage)
                assert solve(Restrictions(lib, raw, mode), t)["level"] == best


def test_forced_isolated_panel_cannot_disappear():
    lib = library()
    lock = Restrictions(lib, [-1, -1, 7, -1, -1], "typed")
    assert solve(lock, target())["level"] == 0
    assert solve(lock, target(isolated=True))["level"] == 4
    assert solve(lock, target(isolated=True), cap=0)["level"] == -1
