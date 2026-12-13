"""Decompose matched conditional errors and audit ALL reference gathering ratios."""

import argparse
import json
from pathlib import Path

from check_run_transfer import same_role
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from grade_action_lookup import KNOWN, METHODS
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from score_live_address import cohorts
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from solve_local_seam_graph import residual

from sewable.gen.stitch_program import compact

BINS = ("modal", "variable")


def category(r):
    return "modal" if abs(r - 1.1) <= 1e-6 else "variable"


def summarize_case(ref, v, c, b, t, l, g):
    _, decl = reference(ref)
    gathers = {
        pair(o.args["a"], o.args["b"]): o.args["r"]
        for o in decl.constraints
        if o.type == "gather"
    }
    keys = [[pair(*a) for a in d["block"]] for d in t["proof"] if d["stats"]["fail_50"]]
    if (
        any(sum(k in gathers for k in row) != 1 for row in keys)
        or len(keys) != g["scores"]["post"]["critical"]
    ):
        raise ValueError("Changed incompatible runs")
    conflict = [gathers[k] for row in keys for k in row if k in gathers]
    d = v["drafts"]["free"]["drawing"]
    p = (
        parse_output(compact(d["geometry"]), "geometry")[0]
        if d["status"] == "ok"
        else None
    )
    anchors = b["proof"]["free"]["initial"]["ops"] if p else []
    known = {m: c["entries"][c["owners"][m]] for m in KNOWN}
    entries = {**known, **l["entries"]}
    result = {}
    for m in METHODS:
        score = g["scores"][m]
        entry = entries[l["owners"].get(m, m)]
        pred = {pair(*o[1:3]): o for o in entry["ops"]}
        sol = entry["solution"]
        q = restore(p, **sol["step"]) if sol["status"] == "ok" else None
        if len(anchors) != score["matched"] or bool(q) != bool(score["valid"]):
            raise ValueError("Conditional denominator differs")
        z = {}
        failed = set()
        for tag in BINS:
            count = sum(category(r) == tag for r in gathers.values())
            curr = {
                "reference": count,
                "conflict": sum(category(r) == tag for r in conflict),
                "present": int(count > 0),
                "verified": int(count > 0) * score["verified"],
                "complete": int(count > 0) * score["complete"],
                "matched": 0,
                "role": 0,
                "passed": 0,
                "directed_pass": 0,
                "within": 0,
            }
            for o in anchors:
                if o[0] != "gather" or category(o[3]) != tag:
                    continue
                op = pred[pair(*o[1:3])]
                good = same_role(op, o)
                hit = residual(q, o) <= 3
                requested = (
                    good
                    and p.edge(tuple(o[1])).length() * abs(1 / o[3] - 1 / op[3]) <= 3
                )
                curr["matched"] += 1
                curr["role"] += int(good)
                curr["passed"] += int(hit)
                curr["directed_pass"] += int(good and hit)
                curr["within"] += int(requested)
                if not hit:
                    failed.add(tag)
            if curr["matched"] > count:
                raise ValueError("Duplicate match")
            z[tag] = curr
        for tag in BINS:
            z[tag]["complete_with_miss"] = int(
                bool(score["complete"]) and tag in failed
            )
        result[m] = z
    return result


def run(paired, refs, vec, common, base, bounds, projection, grade, out, first):
    roots = [vec, common, base, bounds, projection, grade]
    names = (
        "draw_panel_vectors",
        "project_common_start",
        "grade_panel_vectors",
        "audit_run_ratios",
        "project_action_lookup",
        "grade_action_lookup",
    )
    meta, locks = zip(
        *(inputs(p, "all", k) for p, k in zip(roots, names, strict=True)), strict=True
    )
    hashes = [digest(p / "all/done.json") for p in roots]
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta[3]["paired"] != digest(paired / "paired.json")
        or meta[5]["refs"] != digest(refs)
        or meta[5]["inputs"][:3] != hashes[:3]
        or meta[5]["inputs"][-1] != hashes[4]
    ):
        raise ValueError("Different inputs")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {**meta[5]["helpers"], **signature(names)},
            "inputs": hashes,
            "refs": digest(refs),
        },
    )
    stamp = digest(out / "protocol.json")
    rows = []
    files = {}
    for i, ref in enumerate(cohort(paired, refs)[: 8 if first else 500], 1):
        f = f"case_{i:03d}.json"
        v, c, b, t, l, g = [checked(p, h, i) for p, h in zip(roots, locks, strict=True)]
        hh = [h[f] for h in locks]
        if (
            g["input"][:3] != hh[:3]
            or g["input"][-1] != hh[4]
            or t["unseen"] != g["unseen"]
        ):
            raise ValueError("Wrong case")
        data = summarize_case(ref, v, c, b, t, l, g)
        row = {
            "rank": i,
            "input": hh,
            "source": stamp,
            "values": data,
            **{k: g[k] for k in ("population", "unseen", "novel")},
        }
        record_json(out / f, json.loads(compact(row)))
        files[f] = digest(out / f)
        rows.append(row)
        if i % 100 == 0:
            print(i, flush=True)
    if len(rows) != (8 if first else 500):
        raise ValueError("Missing inputs")
    table = []
    for tag, group in [("pilot", rows)] if first else cohorts(rows):
        for m in METHODS:
            for k in BINS:
                values = [r["values"][m][k] for r in group]
                table.append(
                    {
                        "support": tag,
                        "method": m,
                        "rule": k,
                        "n": len(group),
                        **{field: sum(v[field] for v in values) for field in values[0]},
                    }
                )
    finish(out, "first" if first else "all", files, {"amounts.csv": table})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in (
        "paired",
        "refs",
        "vec",
        "common",
        "base",
        "bounds",
        "projection",
        "grade",
        "out",
    ):
        ap.add_argument(name, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
