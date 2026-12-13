"""Necessary movement at straight paired seams, ignoring direction and joint closure."""

import argparse
import json
from itertools import pairwise
from pathlib import Path

import numpy as np
from anonymous_pattern import supervision
from audit_stitch_novelty import records
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, record_json
from score_stitch_program import parse_output
from seam_fragments import signature
from seam_reach import floor_error, length_interval

from sewable.core.geometry import Line
from sewable.gen.stitch_program import compact, expand
from sewable.gen.train import target_of

TESTS = {
    "free": ("draft", "free", "late", "declared", "oracle"),
    "linked": ("linked_draft", "linked", "linked_oracle"),
}
RADII = (10, 20, 30, 40)


def blocked(a, b, t, r):
    if not isinstance(a, Line) or not isinstance(b, Line) or r < 0:
        raise ValueError("Straight edges only")
    # Allow an extra 0.01 mm per vertex to cover round trips in the neural decoder.
    margin = r + 0.01
    return (
        floor_error(
            t, length_interval(a, margin, margin), length_interval(b, margin, margin)
        )
        > 3.00001
    )


def straight(p, ops):
    result = {}
    for j, t in enumerate(ops):
        a, b = [p.edge(tuple(k)) for k in t[1:3]]
        if isinstance(a, Line) and isinstance(b, Line):
            result[j] = (a, b, t)
    return result


def audit_draw(record, ops, arm):
    root, *variants = TESTS[arm]
    drawing = record["drawings"][root]
    if drawing["status"] != "ok":
        raise ValueError("Missing draft")
    obj = drawing["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    edges = straight(p, ops)
    sets = {r: {j for j, v in edges.items() if blocked(*v, r)} for r in RADII}
    for a, b in pairwise(RADII):
        if not sets[b] <= sets[a]:
            raise ValueError("Non-monotone reach")
    for m in variants:
        z = record["drawings"][m]
        if z["status"] != "ok":
            raise ValueError("Changed valid cohort")
        if record["scores"][m]["feasible"] and sets[20]:
            raise ValueError("Contradicted bound")
        q = parse_output(compact(z["geometry"]), "geometry")[0]
        after = straight(q, ops)
        if set(edges) != set(after):
            raise ValueError("Edge types changed")
        for name, panel in p.panels.items():
            for i, e in enumerate(panel.edges):
                if np.linalg.norm(e.pts[0] - q.edge((name, i)).pts[0], ord=1) > 10.001:
                    raise ValueError("Decoder budget")
        if any(not blocked(*after[j], 10) for j in sets[20]):
            raise ValueError("Unexpected reach after generation")
    kind = {
        k: sum(ops[j][0] == k for j in sets[20])
        for k in ("gather", "seam_equal", "ease")
    }
    return {
        "straight": len(edges),
        "seams": len(ops),
        "blocked": {str(r): sorted(s) for r, s in sets.items()},
        "types": kind,
        "pred_feasible": record["scores"][arm]["feasible"],
        "oracle_feasible": record["scores"][variants[-1]]["feasible"],
    }


def summarize(rows):
    table = []
    for tag, subset in (
        ("all", rows),
        ("other", [r for r in rows if r["population"] == "other"]),
        ("source_ok", [r for r in rows if r["source_ok"]]),
    ):
        if not subset:
            continue
        for m in TESTS:
            v = [r["bounds"][m] for r in subset]
            table.append(
                {
                    "support": "unseen",
                    "n": len(rows),
                    "subset": tag,
                    "cases": len(v),
                    "method": m,
                    **{
                        k: sum(r[k] for r in v)
                        for k in (
                            "seams",
                            "straight",
                            "pred_feasible",
                            "oracle_feasible",
                        )
                    },
                    **{
                        f"cases_{b}": sum(bool(r["blocked"][str(b)]) for r in v)
                        for b in RADII
                    },
                    **{
                        f"seams_{b}": sum(len(r["blocked"][str(b)]) for r in v)
                        for b in RADII
                    },
                    **{
                        k: sum(r["types"][k] for r in v)
                        for k in ("gather", "seam_equal", "ease")
                    },
                }
            )
    return table


def run(paired, replay, audit, draw, out, first):
    part = "first" if first else "all"
    n = 8 if first else 111
    meta, files = inputs(draw, part, "check_closed_targets")
    control, af = inputs(audit, "all", "audit_action_addresses")
    rm, _ = inputs(replay, "all", "replay_unseen_actions")
    src = paired / "program.val.jsonl"
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or rm["program"] != digest(src)
        or meta["archives"][0] != digest(replay / "all/done.json")
        or meta["archives"][1] != digest(audit / "all/done.json")
    ):
        raise ValueError("Wrong archive")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **control["helpers"],
                **meta["helpers"],
                **signature(("check_closed_targets", "seam_reach")),
            },
            "parents": [digest(z / "protocol.json") for z in (audit, draw)],
            "program": digest(src),
            "radii": list(RADII),
            "allowance": 0.01,
        },
    )
    stamp = digest(out / "protocol.json")
    dst = {}
    rows = []
    for i, item in enumerate(records(src), 1):
        f = out / f"case_{i:03d}.json"
        if f.name not in files:
            continue
        r = checked(draw, files, i)
        a = checked(audit, af, i)
        if (
            item["split"] != "val"
            or r["audit"] != af[f.name]
            or r["population"] != a["population"]
        ):
            raise ValueError("Unpaired")
        obj = json.loads(target_of(item))
        g, _, _, _, _, order, labels = supervision(obj)
        ops = expand(g, [labels[j] for j in order])
        row = {
            "source": stamp,
            "input": files[f.name],
            "rank": i,
            "population": r["population"],
            "source_ok": a["stats"]["source_feasible"],
            "bounds": {m: audit_draw(r, ops, m) for m in TESTS},
        }
        rows.append(row)
        record_json(f, row)
        dst[f.name] = digest(f)
    if len(rows) != n:
        raise ValueError("Lost designs")
    finish(out, part, dst, {"summary.csv": summarize(rows)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "replay", "audit", "draw", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
