"""Reconcile the command-only contrasts with the full sealed structure results."""

import csv
from collections import Counter
from pathlib import Path

import pytest

from experiments.structure.audit_height_addresses import (
    CONTROLS,
    KEYS,
    PARTS,
    partition,
)


def read(name):
    with (Path(__file__).resolve().parents[1] / "reports" / (name + ".csv")).open(
        encoding="ascii"
    ) as f:
        return list(csv.DictReader(f))


def test_changes():
    base = {(r["group"], r["arm"]): r for r in read("supervision_scores")}
    data = read("height_named_changes")
    assert (
        len(data) == len({(r["group"], r["control"], r["change"]) for r in data}) == 60
    )
    for g in ("all", "unseen", "novel"):
        a = base[g, "height"]
        for k in ("lookup", *CONTROLS):
            b = a if k == "lookup" else base[g, k]
            subset = [r for r in data if (r["group"], r["control"]) == (g, k)]
            assert {r["change"] for r in subset} == set(PARTS)
            t = Counter()
            for row in subset:
                s = {m: int(row[m]) for m in KEYS}
                assert s["height_named"] - s["other_named"] == s["gain"] - s["loss"]
                assert s["gain"] + s["loss"] <= s["n"]
                assert s["common_n"] <= min(s["height_complete"], s["other_complete"])
                assert (
                    max(s["common_hits"], s["other_common_hits"]) <= s["common_match"]
                )
                assert s["common_match"] <= min(s["height_match"], s["other_match"])
                if k == "lookup" and row["change"] not in (
                    "identical",
                    "command",
                    "failure",
                ):
                    assert s["n"] == 0
                if row["change"] in ("identical", "command"):
                    assert s["common_n"] == s["height_complete"] == s["other_complete"]
                    assert s["height_match"] == s["other_match"]
                if row["change"] == "identical":
                    assert (
                        s["height_hits"] == s["other_hits"]
                        and s["gain"] == s["loss"] == 0
                    )
                t.update(s)
            assert t["n"] == int(a["n"]) == int(b["n"])
            for m in ("match", "complete", "hits", "named"):
                assert t["height_" + m] == int(a[m])
                assert t["other_" + m] == int(
                    b["mode_" + m if k == "lookup" and m in ("hits", "named") else m]
                )


def test_renamed_slots_are_not_command_changes():
    p = {"actions": [1], "slots": [2, 3], "stitches": [0], "operations": [0]}
    assert partition(p, p) == "identical"
    assert partition(p, dict(p, operations=[1])) == "command"
    assert partition(p, dict(p, slots=[3, 2], operations=[1])) == "renamed"
    assert partition(p, dict(p, actions=[2])) == "plan"
    assert partition(p, {}) == "failure"
    with pytest.raises(ValueError):
        partition(p, dict(p, stitches=[1]))
