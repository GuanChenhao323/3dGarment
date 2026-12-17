"""Localize reference-length losses relative to Erase on the same stitched graphs."""

import argparse
import json
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from ordered_maps import alternatives, bounds
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_rule_recovery import agreement, expected
from score_stitch_program import parse_output, reference
from screen_panel_edits import lengths
from seam_fragments import signature
from stitch_topology import structure

from sewable.check.seamline import seam_line_residual
from sewable.gen.stitch_program import compact, expand

CATEGORIES = (
    "equality",
    "gather",
    "reverse",
    "matched",
    "bound",
    "unchanged_ease",
    "unchanged_other",
)


def category(op, changed, kind, agree):
    if not changed:
        return "unchanged_ease" if op[0] == "ease" else "unchanged_other"
    if op[0] != "ease":
        raise ValueError("Changed non-ease target")
    if kind == "seam_equal":
        return "equality"
    if kind == "gather":
        return "gather"
    if kind != "ease":
        raise ValueError("Unknown request")
    if not agree.get("side"):
        return "reverse"
    return "matched" if agree.get("three") else "bound"


def classify(blocks, ops, changed, base, new, truth):
    def score(m):
        passed = True
        bad = set()
        for op, touched in zip(ops, changed, strict=True):
            a, b = map(tuple, op[1:3])
            if a not in m:
                continue
            x, y = m[a], m[b]
            kind, side, val, length = truth[pair(x, y)]
            if side == y:
                a, b = b, a
            elif side != x:
                raise ValueError("Missing donor")
            passed &= seam_line_residual(kind, base[a], base[b], val) <= 3
            if seam_line_residual(kind, new[a], new[b], val) > 3:
                bad.add(
                    category(op, touched, kind, agreement(kind, val, length, op, a))
                )
        return (
            [passed, not bad]
            + [passed and k not in bad for k in CATEGORIES]
            + [passed and bad <= {k} for k in CATEGORIES]
        )

    (baseline, _), (interval, _), *options = bounds(blocks, score)
    if not baseline or interval:
        raise ValueError("Loss failed replay")
    # On admissible Erase witnesses a category is necessary iff we cannot avoid it.
    return {
        k: {"necessary": 1 - options[i][0], "only": options[i + len(CATEGORIES)][0]}
        for i, k in enumerate(CATEGORIES)
    }


def solved(e, addr):
    p = parse_output(compact(e["drawing"]["geometry"]), "geometry")[0]
    return lengths(restore(p, **e["solution"]["step"]), addr)


def case(z, c, ref):
    if not z["ordered"]:
        return {}
    a, b = (z["scores"][k]["after"] for k in ("erase", "interval"))
    if not a["possible"] or b["possible"]:
        return {}
    base, new = [c["entries"][c["owners"][k]] for k in ("erase", "interval")]
    if base["rules"] != new["rules"] or base["solution"]["status"] != "ok":
        raise ValueError("Invalid comparison")
    out = {
        k: {f: r[f] for f in ("rule_any", "joint_any", "own", "clean")}
        for k, r in zip(("erase", "interval"), (a, b), strict=True)
    }
    if new["solution"]["status"] != "ok":
        return {**out, "failed": 1}
    obj = base["drawing"]["geometry"]
    graph = structure(obj)
    if structure(new["drawing"]["geometry"]) != graph:
        raise ValueError("Graph changed")
    ops = expand(obj, base["rules"])
    changed = [x != y for x, y in zip(base["goal"], new["goal"], strict=True)]
    if not any(changed):
        raise ValueError("Loss without a change")
    addr = {p for x, y, _ in graph[1] for p in (x, y)}
    blocks = alternatives(graph, structure(json.loads(ref["geometry_text"])))
    flags = classify(
        blocks,
        ops,
        changed,
        solved(base, addr),
        solved(new, addr),
        expected(*reference(ref)),
    )
    return {**out, "failed": 0, "categories": flags}


def tables(rows):
    loses = [r["loss"] for r in rows if r["loss"]]
    if len(rows) == 500 and len(loses) != 20:
        raise ValueError("Changed selection")
    solved = [r for r in loses if not r["failed"]]
    info = {"n": len(rows), "losses": len(loses), "failed": len(loses) - len(solved)}
    for k in ("erase", "interval"):
        for f in ("rule_any", "joint_any", "own", "clean"):
            info[k + "_" + f] = sum(r[k][f] for r in loses)
    return {
        "ease_loss.csv": [
            {
                "category": k,
                **info,
                **{
                    f: sum(r["categories"][k][f] for r in solved)
                    for f in ("necessary", "only")
                },
            }
            for k in CATEGORIES
        ]
    }


def run(root, paired, refs, first, published):
    private(root)
    out = root / "ease_loss"
    meta, f = inputs(root / "order_allocation", "all", "audit_order_allocation")
    _, g = inputs(root / "cone_draw", "all", "draw_cone")
    radius, _ = inputs(root / "ordered_radius", "all", "audit_neutral_order")
    neutral = read(root / "neutral_grade/protocol.json")
    if (
        meta["sources"]["cone_draw"] != digest(root / "cone_draw/all/done.json")
        or meta["sources"]["ordered_radius"]
        != digest(root / "ordered_radius/all/done.json")
        or radius["sources"]["neutral_grade"]
        != digest(root / "neutral_grade/all/done.json")
        or neutral["refs"] != digest(refs)
        or neutral["paired"] != digest(paired / "paired.json")
    ):
        raise ValueError("Changed sources")
    stamp = {
        "code": digest(Path(__file__)),
        "plan": digest(Path("docs/ease-loss.md")),
        "inputs": digest(root / "order_allocation/all/done.json"),
        "helpers": {
            **meta["helpers"],
            **signature(
                (
                    "audit_order_allocation",
                    "score_rule_recovery",
                    "ordered_maps",
                    "draw_cone",
                )
            ),
        },
    }
    if published:
        prev, h = inputs(out, "all", Path(__file__).stem)
        if prev != stamp:
            raise ValueError("Changed protocol")
        rows = [checked(out, h, i) for i in range(1, 501)]
        for name, data in tables(rows).items():
            if (
                render(data) != (out / "all" / name).read_bytes()
                or render(data) != (Path("reports") / name).read_bytes()
            ):
                raise ValueError("Changed counts")
        print("Verified loss localization")
        return
    old = None if first else inputs(out, "first", Path(__file__).stem)[1]
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        z = checked(root / "order_allocation", f, i)
        if z["input"]["cone_draw"] != g[name]:
            raise ValueError("Unpaired")
        loss = case(z, checked(root / "cone_draw", g, i), truth[i - 1])
        rows.append({"rank": i, "input": f[name], "loss": loss})
    data = tables(rows)
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", stamp)
    saved = {}
    for row in rows:
        i = row["rank"]
        name = f"case_{i:03d}.json"
        row["source"] = digest(out / "protocol.json")
        row = json.loads(compact(row))
        if old and i in PILOT and checked(out, old, i) != row:
            raise ValueError("Changed pilot")
        record_json(out / name, row)
        saved[name] = digest(out / name)
    finish(out, "first" if first else "all", saved, data)
    print(render(data["ease_loss.csv"]).decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--first", action="store_true")
    mode.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
