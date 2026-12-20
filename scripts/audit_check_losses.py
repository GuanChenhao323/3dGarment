"""Post hoc diagnosis of paired verification changes on generated Typed Sum outlines."""

import argparse
from collections import Counter
from pathlib import Path

from check_plan_evidence import render
from check_request_gate import radius
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from free_boundary_lengths import restore
from grade_joint_commands import ALL
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual
from trace_command_transfer import SOURCES

from sewable.gen.stitch_program import compact, expand


def pair(x):
    return tuple(sorted(map(tuple, x[1:3])))


def reason(ref, op):
    if pair(ref) != pair(op):
        raise ValueError("Different operands")
    if ref[0] != op[0]:
        return "type"
    if ref[0] == "seam_equal":
        return "same"
    if tuple(ref[1]) != tuple(op[1]):
        return "direction"
    return "value" if op[3] != ref[3] else "same"


def audit(d, g, s):
    a, b = [g["scores"][s][m] for m in ("original", "mode")]
    if a["verified"] == b["verified"]:
        return None
    change = "gain" if a["verified"] else "loss"
    loser = "mode" if a["verified"] else "original"
    z = g["scores"][s][loser]
    e = d["entries"][d["runs"][s][loser]]
    w = d["entries"][d["runs"][s]["original" if loser == "mode" else "mode"]]
    i = e["draft"]
    if w["draft"] != i or not z["complete"]:
        raise ValueError("Inconsistent base")
    obj = d["drawings"][i]["geometry"]
    ops = expand(obj, e["rules"])
    alt = expand(obj, w["rules"])
    lookup = {pair(x): x for x in ops}
    other = {pair(x): x for x in alt}
    oracle = g["proofs"][i]["initial"]["ops"]
    if not len(lookup) == len(other) == len(oracle) == len(ops):
        raise ValueError("Duplicate")
    p = parse_output(compact(obj), "geometry")[0]
    q = restore(p, **e["solution"]["step"])
    errors = []
    for ref in oracle:
        if residual(q, ref) <= 3:
            continue
        x = lookup[pair(ref)]
        y = other[pair(ref)]
        errors.append(
            [
                reason(ref, x),
                ref[0],
                x[0],
                y[0],
                reason(ref, y),
                int(residual(q, x) > 3),
            ]
        )
    if len(errors) != z["over"]:
        raise ValueError("Wrong count")

    def outside(first, second):
        r = radius(p, [*first, *second])
        return int(r is None or r > 10.00001)

    return {
        "change": change,
        "errors": errors,
        "own": z["self_pass"],
        "outside_ref": outside(ops, oracle),
        "outside_alt": outside(ops, alt),
    }


def tables(rows, first):
    if first:
        return {}
    causes = Counter()
    totals = []
    for k in ("loss", "gain"):
        selected = [
            (r["rank"], v)
            for r in rows
            for v in r["runs"].values()
            if v and v["change"] == k
        ]
        for _, v in selected:
            for item in v["errors"]:
                causes[(k, *item)] += 1
        totals.append(
            {
                "change": k,
                "events": len(selected),
                "designs": len({i for i, _ in selected}),
                "own": sum(v["own"] for _, v in selected),
                "with_error": sum(bool(v["errors"]) for _, v in selected),
                "outside_ref": sum(v["outside_ref"] for _, v in selected),
                "outside_alt": sum(v["outside_alt"] for _, v in selected),
                **{
                    c: sum(any(a[0] == c for a in v["errors"]) for _, v in selected)
                    for c in ("type", "direction", "value", "same")
                },
            }
        )
    keys = (
        "change",
        "reason",
        "reference",
        "failing",
        "passing",
        "pass_difference",
        "own_error",
    )
    return {
        "checkloss_seams.csv": [
            {**dict(zip(keys, key, strict=True)), "count": n}
            for key, n in sorted(causes.items())
        ],
        "checkloss_cases.csv": totals,
    }


def run(root, first, published):
    private(root)
    out = root / "check_losses"
    sources = SOURCES[2:]
    idx = []
    for k, script, h in sources:
        _, f = inputs(root / k, "all", script)
        if digest(root / k / "all/done.json") != h:
            raise ValueError("Different archives")
        idx.append(f)
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                "check_request_gate",
                "trace_command_transfer",
                "grade_joint_commands",
                "marginal_draw",
                "repeat_typed_grade",
                "free_boundary_lengths",
                "score_stitch_program",
                "solve_local_seam_graph",
                "shared_lengths",
                "minimum_seam_radius",
                "repair_rectangular_panels",
            )
        ),
        "sources": [h for _, _, h in sources],
    }
    rows = []
    for i in PILOT if first else range(1, 501):
        keys = [f[f"case_{i:03d}.json"] for f in idx]
        d, g = [
            checked(root / k, f, i) for (k, _, _), f in zip(sources, idx, strict=True)
        ]
        if g["input"][0] != keys[0]:
            raise ValueError("Wrong pair")
        rows.append(
            {"rank": i, "input": keys, "runs": {s: audit(d, g, s) for s in ALL}}
        )
    part = "first" if first else "all"
    t = tables(rows, first)
    if not published:
        seal(out, stamp, rows, first, t)
    info, files = inputs(out, part, Path(__file__).stem)
    if info != stamp:
        raise ValueError("Changed protocol")
    for r in rows:
        if checked(out, files, r["rank"]) != {
            **r,
            "source": digest(out / "protocol.json"),
        }:
            raise ValueError("Changed case")
    for name, data in t.items():
        f = out / part / name
        if (
            render(data) != f.read_bytes()
            or published
            and render(data) != (Path("reports") / name).read_bytes()
        ):
            raise ValueError("Table drift")
        print(name, digest(f))
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    opts = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        opts.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
