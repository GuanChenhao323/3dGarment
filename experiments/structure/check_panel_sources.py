"""Check accepted drawings and quantify the remaining fixed-assignment opportunity."""

import argparse
from pathlib import Path

from check_plan_evidence import render
from draw_port_stream import checked
from plan_conditional_links import private
from predict_stitch_program import read

from experiments.structure import grade_panel_sources as g

FULL = "fa0e5cf1dc06d726ff2b0dd9e2403796291f403ebf4e30c1ffd1e2de12a7979e"


def category(v):
    if not v["complete"]:
        return "unmatched"
    if not v["full_rule"]:
        return "commands"
    if not v["joint"]:
        return "geometry"
    return "joint"


def summary(rows):
    out = []
    for k in g.RULES:
        for reason in (
            "already",
            "none",
            "rejection",
            "accepted",
            "exhausted",
            "truncated",
        ):
            group = [
                r
                for r in rows
                if (
                    r["outcome"][k]["truncated"]
                    if reason == "truncated"
                    else r["outcome"][k]["reason"] == reason
                )
            ]
            for stage in ("whole", "mix"):
                key = stage + "_" + k
                result = [x["scores"][key][k] for x in group]
                counts = [category(x) for x in result]
                out.append(
                    {
                        "rule": k,
                        "search": reason,
                        "stage": stage,
                        "n": len(result),
                        **{
                            t: counts.count(t)
                            for t in ("unmatched", "commands", "geometry", "joint")
                        },
                        "unseen_joint": sum(
                            x["unseen"] * x["scores"][key][k]["joint"] for x in group
                        ),
                        "novel_joint": sum(
                            x["novel"] * x["scores"][key][k]["joint"] for x in group
                        ),
                    }
                )
    return out


def run(root, paired, refs, published):
    private(root)
    model = g.model
    grade = g.earlier.grade.old.verify(root / g.STUDY, FULL)
    pred = g.earlier.grade.old.verify(root / model.STUDY, g.DRAW)
    for a, stamp in ((grade, g.protocol(paired, refs)), (pred, model.protocol(paired))):
        if read(a[0] / "protocol.json") != stamp:
            raise ValueError("Stale sources")
    data = []
    src = model.sources(root, paired)
    for i in range(1, 501):
        v = checked(*grade, i)
        p = checked(*pred, i)
        if v["input"] != pred[1][f"case_{i:03d}.json"]:
            raise ValueError("Missing input")
        entries, heads, proof = model.case(src, i)
        if p["input"] != proof:
            raise ValueError("Broken chain")
        for k in g.RULES:
            trial = p["proposals"][k]
            a, b = [v["scores"][m + "_" + k] for m in ("whole", "mix")]
            if not trial["accepted"]:
                if a != b:
                    raise ValueError("Unexpected fallback")
                continue
            if g.compact(model.propose(entries, k, heads[k])) != g.compact(trial):
                raise ValueError("Cannot reproduce selection")
            if not b[k]["self_pass"] or b[k]["t1_fail"] or a[k]["joint"]:
                raise ValueError("Unsafe switch")
        data.append(v)
    for name, table in g.tables(data).items():
        if (
            render(table) != (grade[0] / "all" / name).read_bytes()
            or render(table) != Path("reports", name).read_bytes()
        ):
            raise ValueError("Aggregate mismatch")
    blob = render(summary(data))
    if published and blob != Path("reports/panel_source_breakdown.csv").read_bytes():
        raise ValueError("Wrong breakdown")
    print(blob.decode("ascii"), end="")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "paired", "refs"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
