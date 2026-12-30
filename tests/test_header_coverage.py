"""Test that the two counts travel together and that rejected completions stay separate."""

from collections import Counter

import pytest
from header_coverage import fields, summarize, support


def output(p, s, parsed):
    text = f'{{"meta":{{"units":"mm","n_panels":{p},"n_stitches":{s},"compact_mirror":0}},"panels":['
    return fields(text, Counter({(2, 2): 5}), (3, 4), (p, s) if parsed else None)


def test_different_sources_cannot_supply_one_correct_pair():
    row = {"geometry": output(3, 6, True), "program": output(2, 4, True)}
    v = summarize(row)
    assert v["panels"] and v["stitches"] and not v["both"]
    assert not v["parsed_both"]


def test_dead_end_keeps_raw_counts_without_yielding_a_valid_drawing():
    row = {"geometry": output(3, 4, False), "program": output(2, 2, True)}
    v = summarize(row)
    assert v["both"] and not v["parsed_both"]
    assert not row["geometry"]["supported"] and row["program"]["supported"]


def test_agreement_and_missing_header():
    bad = fields("", Counter(), (3, 4), None)
    both = output(2, 2, True)
    assert not summarize({"geometry": bad, "program": bad})["same"]
    assert summarize({"geometry": both, "program": both})["shared_wrong"]
    with pytest.raises(ValueError):
        fields("", Counter(), (3, 4), (3, 4))
    r = support(
        [
            {
                "geometry": bad,
                "program": both,
                "panel_known": True,
                "stitch_known": True,
                "frequency": 0,
            }
        ],
        "test",
    )
    assert r["panel_known"] == r["stitch_known"] == 1 and not r["pair_known"]
