"""Guard the denominators behind the two distinct generator comparisons."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def pick(name, **keys):
    with (ROOT / "reports" / (name + ".csv")).open(encoding="utf8") as f:
        (row,) = [
            r for r in csv.DictReader(f) if all(r[k] == v for k, v in keys.items())
        ]
    return {k: int(v) for k, v in row.items() if v.isdigit()}


def test_slot_comparison():
    def final(group, arm="aa"):
        return pick("joint_timing_scores", group=group, arm=arm, stage="final")

    for group, expected in [("unseen", (111, 14, 8, 7)), ("novel", (42, 2, 1, 1))]:
        r = final(group)
        assert tuple(r[k] for k in ("n", "complete", "verified", "joint")) == expected
    aa, ma = final("all"), final("all", "ma")
    brief = (ROOT / "paper/brief.md").read_text(encoding="utf8")
    assert (
        "Neither 8B generator" in brief
        and "14 complete matches, eight verified drawings and seven Joint passes"
        in brief
    )
    assert (
        f"Joint passes from {ma['joint']} to {aa['joint']} but raised cutting failures from {ma['t1_fail']} to {aa['t1_fail']}"
        in brief
    )


def test_boundary_decomposition():
    for key, count in [("exact", (211, 132, 77, 2)), ("sewn", (125, 63, 43, 19))]:
        r = pick("boundary_strata", group="signed", boundary=key)
        assert tuple(r[k] for k in ("n", "a", "panel_block", "edge_block")) == count
        assert sum(count[1:]) == count[0]
    assert "sewn_order_transfer.svg" in (ROOT / "paper/manuscript.md").read_text(
        encoding="utf8"
    )
