"""Check sealed drawing records, recompute all public totals and cross-check strata."""

import argparse
from collections import Counter
from pathlib import Path

from check_plan_evidence import render
from draw_port_stream import checked
from plan_conditional_links import private
from predict_stitch_program import digest, read

from experiments.structure import backoff_sewn, draw_sewn, joint_sewn
from experiments.structure import evaluate_walk as base


def load(root, key, phase):
    folder = root / key / phase
    base.check(folder, "first")
    base.check(folder, "all")
    files = read(folder / "all/done.json")["files"]
    if {k for k in files if k.endswith(".json")} != {
        f"case_{i:03d}.json" for i in range(1, 501)
    }:
        raise ValueError("Wrong set of cases")
    return lambda i: checked(folder, files, i)


def verify(root, key, mod, stage, comparisons):
    before = load(root, key, stage)
    after = load(root, key, "grade")
    folder = root / key
    source = digest(folder / stage / "all/done.json")
    spec = read(folder / "grade/protocol.json")
    if (
        spec["pred"] != source
        or spec["spec"] != digest(mod.SPEC)
        or spec["code"] != digest(Path(mod.__file__))
    ):
        raise ValueError("Protocol mismatch")
    rows = []
    for i in range(1, 501):
        rec = before(i)
        grade = after(i)
        if key == "slot_drawings":
            if grade["input"]["draw8"] != rec["input"]:
                raise ValueError("Drawing drift")
            for a in draw_sewn.ARMS:
                scores = grade[a]["scores"]
                if grade[a]["use"] != rec[a]["projection"]["use"]:
                    raise ValueError("Changed projection")
                comparisons[i, a] = scores
        elif key == "slot_joint":
            if any(grade["input"][k] != h for k, h in rec["input"].items()):
                raise ValueError("Joint drawing drift")
            comparisons[i, "joint"] = grade["scores"]
        else:
            for a in backoff_sewn.STREAMS:
                z = grade[a]
                table = comparisons[i, a]
                if (
                    z["use"] != rec[a]["use"]
                    or z["selected"] != backoff_sewn.subset(table[z["use"]])
                    or z["named"] != backoff_sewn.subset(table["named"])
                ):
                    raise ValueError("Wrong decision or outcome")
        rows.append(grade)
    for name, table in mod.tables(rows).items():
        if (
            not render(table)
            == (folder / "grade/all" / name).read_bytes()
            == Path("reports", name).read_bytes()
        ):
            raise ValueError("Changed report " + name)
    print(key, source, digest(folder / "grade/all/done.json"), flush=True)


def run(root):
    private(root)
    scores = {}
    for key, mod, stage in (
        ("slot_drawings", draw_sewn, "execute"),
        ("slot_joint", joint_sewn, "execute"),
        ("slot_guard", backoff_sewn, "predict"),
    ):
        verify(root, key, mod, stage, scores)
    for a in backoff_sewn.STREAMS:
        for m in ("named", "ordinal"):
            n = Counter()
            for i in range(1, 501):
                r = scores[i, a][m]
                if (
                    not 0
                    <= r["joint"]
                    <= min(r["full_rule"], r["verified"])
                    <= r["complete"]
                    or r["verified"] > r["t2"]
                ):
                    raise ValueError("Invalid success")
                n.update({k: r[k] for k in ("full_rule", "joint", "verified", "t2")})
            print(a, m, dict(n))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run(**vars(p.parse_args()))
