"""Cross-check the permutation counts with the complete production checker."""

import itertools
from dataclasses import replace
from pathlib import Path

import pytest

from experiments.structure.panel_permutations import count_orders, domains
from sewable.eval import metrics
from sewable.eval.sewability import intent_transfer
from tests.test_reference_order_t2 import example, score


@pytest.mark.parametrize(
    "delta,remove_anchor,reverse_stitches",
    [(0, False, False), (2, False, False), (0, True, True), (0, False, True)],
)
def test_retained_and_lost_seams(monkeypatch, delta, remove_anchor, reverse_stitches):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from paired_order_margins import count_grade, decisions

    target, graph = example(delta)
    seams = target.stitches[:-1] if remove_anchor else target.stitches
    if reverse_stitches:
        seams = [replace(s, a=s.b, b=s.a) for s in seams]
    p = replace(target, stitches=seams)
    samples = metrics._geoms(target, 2.0, "centroid")
    names = [g.name for g in samples]
    group = domains([tuple(map(tuple, g.samples)) for g in samples] + [None])
    total = count_orders(group, [])
    _, info = intent_transfer(p, target, graph)
    slots = {pn: names.index(gn) for pn, gn, _ in info["matching"]["pairs"]}
    options = list(decisions(p, target, graph, slots, group, names))
    truth = []
    for perm in itertools.permutations(range(len(names))):
        if any(not group[i] & (1 << x) for i, x in enumerate(perm)):
            continue
        other = replace(
            target, panels={names[i]: target.panels[names[i]] for i in perm}
        )
        matched, _, passed = score(p, other, graph)
        t2 = int(bool(matched) and passed)
        complete = int(matched == len(seams) == len(target.stitches))
        truth.append(
            (
                (*perm, len(names)),
                {"t2": t2, "complete": complete, "strict": t2 * complete},
            )
        )
    assert len(truth) == total == (1 if delta else 2)
    result = count_grade(p, group, options, not remove_anchor, total, truth)
    assert result == {key: sum(t[key] for _, t in truth) for key in result}
    assert result["t2"] == 1
