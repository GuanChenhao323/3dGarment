"""Cross-check transition counts without the private assignments."""

import csv

from tests.test_cross_attach_reports import ROOT, read


def test_transition_accounting():
    t = {(r["group"], r["layout"], r["policy"]): r for r in read("cross_reader_scores")}
    effect = {
        (r["group"], r["contrast"], r["metric"]): r for r in read("cross_reader_pairs")
    }
    with (ROOT / "cross_transitions.csv").open(encoding="ascii") as f:
        paths = list(csv.DictReader(f))
    assert len(
        {
            (r["group"], r["layout"], r["lookup"], r["attached"], r["executed"])
            for r in paths
        }
    ) == len(paths)
    split = read("cross_split")
    assert len(split) == 12
    policies = {"lookup": "mode", "attached": "attach_image", "executed": "image"}
    for (g, a, k), v in t.items():
        if k != "mode":
            continue
        records = [r for r in paths if r["group"] == g and r["layout"] == a]
        cases = {
            r["complete"]: r for r in split if r["group"] == g and r["layout"] == a
        }
        assert sum(int(r["n"]) for r in records) == v["n"]
        assert (
            cases[1]["n"] == v["complete"] and cases[0]["n"] + cases[1]["n"] == v["n"]
        )
        for label, method in policies.items():
            assert (
                sum(int(r["n"]) for r in records if r[label] == "joint")
                == t[g, a, method]["joint"]
            )
            assert (
                sum(
                    int(r["n"])
                    for r in records
                    if r[label]
                    not in ("partial", "generation", "projection", "command")
                )
                == t[g, a, method]["full_rule"]
            )
        for field in ("joint", "verified", "t2"):
            p = effect[g, a + "_image_vs_mode", field]
            for key, axis in (("gain", "positive"), ("loss", "negative")):
                assert sum(c[field + "_" + key] for c in cases.values()) == p[axis]
                if field != "t2":
                    assert cases[0][field + "_" + key] == 0
        for x, y in (
            ("executed", "lookup"),
            ("attached", "lookup"),
            ("executed", "attached"),
        ):
            name = a + "_" + policies[x] + "_vs_" + policies[y]
            p = effect[g, name, "joint"]
            assert (
                sum(int(r["n"]) for r in records if r[x] == "joint" and r[y] != "joint")
                == p["positive"]
            )
            assert (
                sum(int(r["n"]) for r in records if r[y] == "joint" and r[x] != "joint")
                == p["negative"]
            )
