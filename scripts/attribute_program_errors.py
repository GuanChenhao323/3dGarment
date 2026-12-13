"""Trace Separate failures at their original independent correspondences. No new grading policy."""

import argparse
from pathlib import Path

from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from score_live_address import cohorts
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from solve_local_seam_graph import residual

from sewable.gen.stitch_program import compact


def reason(s, instruction, op, q):
    if not instruction:
        return "missing" if op[0] == "gather" else "closure"
    if op[0] != "gather":
        return "extra"
    edge = tuple(s[instruction[1]])
    if edge != tuple(op[1]):
        return "reversed"
    donor = q.edge(edge).length()
    return "amount" if donor * abs(1 / instruction[2] - 1 / op[3]) > 3 else "closure"


def measure(ref, row, block, before, grade, control):
    scores = control["scores"]["separate"]
    if not scores["valid"]:
        if not scores["generation_rejected"] or scores["matched"]:
            raise ValueError("Unaccounted failure")
        return []
    m = block["owners"]["separate"]
    e = block["entries"][m]
    p = before["proof"]["late"] if m == "prior" else grade["proof"]["plain"][m]
    tr = p["initial"]
    geom = e["drawing"]["geometry"]
    q = restore(parse_output(compact(geom), "geometry")[0], **e["solution"]["step"])
    gt, truth = reference(ref)
    ids = {pair(s.a, s.b): j for j, s in enumerate(gt.stitches)}
    src = {s["decoded_index"]: s for s in row["seams"]}
    ops = {pair(*v[1:3]): v for v in tr["ops"]}
    links = []
    for i, (s, ins, c) in enumerate(
        zip(geom["stitches"], e["rules"], tr["correspondence"], strict=True)
    ):
        if c["stitch"] != i:
            raise ValueError("Reordered seams")
        if c["source"] != "gt_match":
            if c["source"] != "unmatched" or pair(*s[:2]) in ops:
                raise ValueError("Unknown correspondence")
            continue
        j = ids[pair(*c["gt"])]
        r = src[j]
        op = ops[pair(*s[:2])]
        u, v = map(tuple, c["gt"])
        declared = truth.seam_relation_for_stitch(u, v)
        if not declared.type == r["rule"] == op[0] or tuple(op[1]) != tuple(
            s[int(tuple(declared.args["a"]) != u)]
        ):
            raise ValueError("Address or donor mismatch")
        if (
            op[0] != "seam_equal"
            and op[3] != declared.args["r" if op[0] == "gather" else "r_max"]
        ):
            raise ValueError("Amount mismatch")
        bad = residual(q, op) > 3
        links.append(
            {
                "decoded_index": j,
                "stitch": i,
                "flagged": int(r["class"] != "unflagged"),
                "native": r["masks"][0][-1],
                "rule": op[0],
                "nonmodal": int(op[0] == "gather" and abs(op[3] - 1.1) > 1e-6),
                "reason": reason(s, ins, op, q) if bad else "ok",
            }
        )
    if (
        not len({v["decoded_index"] for v in links}) == len(links) == scores["matched"]
        or sum(v["reason"] != "ok" for v in links) != scores["over"]
    ):
        raise ValueError("Unreproduced decisions")
    return links


def report(rows, first):
    table = []
    cases = []
    for tag, g in [("pilot", rows)] if first else cohorts(rows):
        for label, group in [("all", g), ("complete", [r for r in g if r["complete"]])]:
            if not group:
                continue
            base = {
                "support": tag,
                "n": len(g),
                "subset": label,
                "eligible": len(group),
            }
            links = [s for r in group for s in r["links"]]
            for family in (
                "all",
                "flagged",
                "unflagged",
                "native",
                "consistent",
                "seam_equal",
                "ease",
                "gather",
                "nonmodal",
            ):
                v = [
                    s
                    for s in links
                    if family
                    in (
                        "all",
                        s["rule"],
                        "flagged" if s["flagged"] else "unflagged",
                        "native" if s["native"] else "consistent",
                    )
                    or (family == "nonmodal" and s["nonmodal"])
                ]
                table.append(
                    {
                        **base,
                        "scope": family,
                        "matched": len(v),
                        "over": sum(s["reason"] != "ok" for s in v),
                        **{
                            k: sum(s["reason"] == k for s in v)
                            for k in (
                                "missing",
                                "extra",
                                "reversed",
                                "amount",
                                "closure",
                            )
                        },
                    }
                )
            fail = [[s for s in r["links"] if s["reason"] != "ok"] for r in group]
            fail = [v for v in fail if v]
            cases.append(
                {
                    **base,
                    "failed": len(fail),
                    **{
                        k + "_only": sum(all(s[k] for s in v) for v in fail)
                        for k in ("flagged", "native", "nonmodal")
                    },
                    **{
                        k + "_only": sum(all(s["reason"] == k for s in v) for v in fail)
                        for k in ("missing", "extra", "reversed", "amount", "closure")
                    },
                    "role_only": sum(
                        all(s["reason"] in ("missing", "extra", "reversed") for s in v)
                        for v in fail
                    ),
                    "flagged_any": sum(any(s["flagged"] for s in v) for v in fail),
                    "native_any": sum(any(s["native"] for s in v) for v in fail),
                }
            )
    return {"seams.csv": table, "cases.csv": cases}


def run(paired, refs, trace, draw, before, grade, control, out, first):
    roots = (trace, draw, before, grade, control)
    names = (
        "trace_native_declarations",
        "draw_signed_feed",
        "grade_panel_vectors",
        "grade_signed_feed",
        "grade_geometry_controls",
    )
    meta, h = zip(
        *(inputs(p, "all", k) for p, k in zip(roots, names, strict=True)), strict=True
    )
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or not meta[0]["refs"] == meta[4]["refs"] == digest(refs)
        or meta[0]["paired"] != digest(paired / "paired.json")
    ):
        raise ValueError("Wrong studies")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    *names,
                    "score_coupled_images",
                    "score_stitch_program",
                    "compare_visible_repairs",
                    "free_boundary_lengths",
                    "solve_local_seam_graph",
                    "score_live_address",
                )
            ),
            "refs": digest(refs),
            "inputs": [digest(p / "all/done.json") for p in roots],
        },
    )
    stamp = digest(out / "protocol.json")
    rows = []
    files = {}
    for i, ref in enumerate(cohort(paired, refs)[: 8 if first else 500], 1):
        name = f"case_{i:03d}.json"
        a, b, c, d, e = [checked(p, k, i) for p, k in zip(roots, h, strict=True)]
        hashes = [v[name] for v in h]
        if e["input"][2:] != [hashes[2], hashes[1], hashes[3]]:
            raise ValueError("Mismatched cases")
        links = measure(ref, a, b["paths"]["plain"], c, d, e)
        row = {
            "source": stamp,
            "input": hashes,
            "rank": i,
            "links": links,
            "complete": e["scores"]["separate"]["complete"],
            **{k: e[k] for k in ("population", "unseen", "novel")},
        }
        record_json(out / name, row)
        rows.append(row)
        files[name] = digest(out / name)
    finish(out, "first" if first else "all", files, report(rows, first))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "trace", "draw", "before", "grade", "control", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
