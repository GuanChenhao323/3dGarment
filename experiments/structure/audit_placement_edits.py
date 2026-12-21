"""Diagnose disagreements after the S32 gate, without modifying any policy."""

import argparse
from collections import Counter
from pathlib import Path

import torch
from compare_visible_repairs import pair

from experiments.structure import placement_edits as ed

EDIT = "5ed0663f17f469a4c71f65d911ecfb31f76832d7025c47c92bdf779839f96390"


def reason(op, other):
    if op[0] != other[0]:
        return (op[0], other[0], "kind")
    if op[0] == "seam_equal":
        raise ValueError("Same equality")
    if tuple(op[1]) != tuple(other[1]):
        return (op[0], other[0], "direction")
    if op[3] == other[3]:
        raise ValueError("Same parameter")
    return (op[0], other[0], "amount")


def index(ops):
    out = {pair(*op[1:3]): op for op in ops}
    if len(out) != len(ops):
        raise ValueError("Repeated address")
    return out


def run(root, paired, refs):
    ed.private(root)
    torch.set_num_threads(1)
    old = ed.prev.old
    src = old.grade.model.archive.archives(root, paired)
    verify = old.grade.old.verify
    direct = verify(root / old.grade.model.STUDY, old.grade.DRAW)
    parent = verify(root / ed.prev.STUDY, ed.RECEIPT)
    files = verify(root / ed.STUDY, EDIT)
    if ed.read(files[0] / "protocol.json") != ed.protocol(paired, refs) or ed.read(
        parent[0] / "protocol.json"
    ) != ed.prev.protocol(paired, refs):
        raise ValueError("Prior drift")
    truth = ed.cohort(paired, refs)
    summary = Counter()
    reasons = Counter()
    groups = set()
    xs = []
    for i in range(1, 501):
        x = ed.checked(*files, i)
        y = ed.checked(*parent, i)
        if x["input"] != parent[1][f"case_{i:03d}.json"] or x["group"] != y["group"]:
            raise ValueError("Rank drift")
        xs.append(x)
        head = y["choice"]["mode"]
        z = y["results"][ed.prev.HEADS[head]]["mode"]["program"]
        if z["verified"] != int("mode" in x["edits"]):
            raise ValueError("Eligibility drift")
        if not z["verified"]:
            continue
        edits = x["edits"]["mode"]
        changes = ed.transitions(edits)
        state = (z["self_pass"], z["full_rule"], x["attached"])
        summary[state + ("parents",)] += 1
        for t, c in changes.items():
            summary[state + (t,)] += c
        if not changes["false_gain"]:
            continue
        groups.add(str(x["group"]))
        entry = (
            ed.checked(*direct, i)["entry"]
            if head
            else old.grade.model.archive.source(src, i)[0]
        )
        prepared = ed.propose(entry, "mode")
        _, trace, _ = ed.grade(entry["drawing"], *ed.reference(truth[i - 1]), None)
        if ed.evaluate(prepared, trace["ops"]) != edits:
            raise ValueError("Decision drift")
        oracle = index(trace["ops"])
        pred = index(prepared[1]["program"])
        mode = index(prepared[1]["mode"])
        for e, (_, lens) in zip(edits, prepared[2], strict=True):
            if (
                not e["allowed"]
                and e["approvals"]["program"]
                and not e["approvals"]["mode"]
            ):
                bad = [k for k, o in oracle.items() if not ed.accepts([o], lens)]
                if not bad:
                    raise ValueError("Missing violation")
                for k in bad:
                    reasons[
                        (
                            *reason(oracle[k], pred[k]),
                            mode[k][0],
                            int(ed.accepts([mode[k]], lens)),
                        )
                    ] += 1
    for name, table in ed.tables(xs).items():
        if ed.render(table) != Path("reports", name).read_bytes():
            raise ValueError("Published table drift")
    print("self_pass, full_rule, attachment subset, outcome", sorted(summary.items()))
    print("groups with additional false approvals", len(groups))
    print(
        "reference, prediction, difference, mode, mode accepts seam",
        sorted(reasons.items()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
