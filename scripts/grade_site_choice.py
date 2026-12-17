"""Apply the independent Free correspondence to sealed gather-site predictions."""

import argparse
from pathlib import Path

from audit_construction_anchor import NEUTRAL
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from guard_cut_geometry import failures
from marginal_draw import seal
from minimum_seam_radius import individual
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from score_coupled_images import cohort
from score_rule_recovery import expected, score
from score_stitch_program import parse_output, reference
from score_stitch_vertex import compare
from seam_fragments import signature
from seam_reach import floor_error
from site_choice import ARMS, STAMP
from stitch_topology import structure

from sewable.gen.stitch_program import compact, expand

FILES = {
    "site_choice": "site_choice",
    "neutral_grade": "grade_neutral_joint",
    "typed_construction": "draw_typed_construction",
}


def measure(d, ops, graph):
    if d["status"] != "ok":
        bad = list(range(len(ops)))
        return {"exclusions": bad, "over": bad, "cut": 0, "rejected": 1}
    obj = d["geometry"]
    if structure(obj) != graph:
        raise ValueError("Altered stitches")
    p = parse_output(compact(obj), "geometry")[0]
    bad = compare(p, ops)
    excluded = []
    for j in sorted(bad):
        op = ops[j]
        ranges = [individual(p.edge(tuple(a)), 10.0)[0] for a in op[1:3]]
        if floor_error(op, *ranges) > 3.000001:
            excluded.append(j)
    return {
        "exclusions": excluded,
        "over": sorted(bad),
        "cut": int(bool(failures(p))),
        "rejected": 0,
    }


def evaluate(row, n, old, truth):
    proof = n["proof"]["initial"]
    ops, links = proof["ops"], proof["correspondence"]
    base = old["entries"][old["owners"]["no_ease"]]
    obj = base["drawing"]["geometry"]
    graph = structure(obj)
    t = score(truth, obj["stitches"], expand(obj, base["rules"]), links)["all"]
    if t["match"] != len(ops):
        raise ValueError("Address drift")
    votes = []
    for j, typed, near in row["votes"]:
        link = links[j]
        target = -1 if link["source"] == "unmatched" else int(link["type"] == "gather")
        votes.append([j, target, typed, near])
    cache = {}
    scores = {}
    for k in ARMS:
        entry = row["entries"][row["owners"][k]]
        if k in ARMS[:2]:
            ref = old["entries"][old["owners"][k]]
            if any(ref[u] != v for u, v in entry.items()):
                raise ValueError("Control drift")
        key = compact(entry["drawing"])
        if key not in cache:
            cache[key] = measure(entry["drawing"], ops, graph)
        scores[k] = cache[key]
    return {
        "predicted": len(links),
        "target": len(truth),
        "matched": len(ops),
        "complete": t["complete"],
        "votes": votes,
        "scores": scores,
    }


def advance(r, base, other):
    return int(
        r["excluded"] < min(base["excluded"], other["excluded"])
        and r["rejected"] <= base["rejected"]
        and r["cut"] <= base["cut"]
        and r["clear"] >= base["clear"]
    )


def tables(rows):
    total = {
        k: sum(r[k] for r in rows)
        for k in ("predicted", "target", "matched", "complete")
    }
    if len(rows) != 500 or list(total.values()) != [13992, 14266, 10138, 181]:
        raise ValueError("Different cohort")
    records = []
    votes = [v for r in rows for v in r["votes"]]
    classified = []
    for k in ARMS:
        s = [r["scores"][k] for r in rows]
        baseline = [set(r["scores"]["no_ease"]["exclusions"]) for r in rows]
        count = [set(z["exclusions"]) for z in s]
        clean = [
            r["complete"] and not z["rejected"] and not z["exclusions"]
            for r, z in zip(rows, s, strict=True)
        ]
        rec = {
            "arm": k,
            "images": len(rows),
            **total,
            "rejected": sum(z["rejected"] for z in s),
            "cut": sum(z["cut"] for z in s),
            "over": sum(len(z["over"]) for z in s),
            "excluded": sum(map(len, count)),
            "repaired": sum(len(x - y) for x, y in zip(baseline, count, strict=True)),
            "new": sum(len(y - x) for x, y in zip(baseline, count, strict=True)),
            "clear": sum(clean),
            "better": sum(
                len(x) > len(y) for x, y in zip(baseline, count, strict=True)
            ),
            "worse": sum(len(x) < len(y) for x, y in zip(baseline, count, strict=True)),
        }
        records.append(rec)
        if k == "bisector":
            continue
        selected = [
            (
                y,
                {
                    "no_ease": a,
                    "separate": 1 - a,
                    "nearest": b,
                    "union": 1,
                    "intersection": 0,
                }[k],
            )
            for _, y, a, b in votes
            if y >= 0
        ]
        classified.append(
            {
                "arm": k,
                "images": sum(bool(r["votes"]) for r in rows),
                "conflicts": len(votes),
                "unmatched": len(votes) - len(selected),
                "actual": sum(y for y, v in selected),
                "called": sum(v for y, v in selected),
                "missed": sum(y > v for y, v in selected),
                "spurious": sum(y < v for y, v in selected),
            }
        )
    return {
        "site_screen.csv": records,
        "site_detection.csv": classified,
        "site_gate.csv": [
            {"arm": r["arm"], "advance": advance(r, *records[:2])} for r in records[-2:]
        ],
    }


def run(root, paired, refs, first, published):
    private(root)
    src = {k: inputs(root / k, "all", s) for k, s in FILES.items()}
    h = {k: digest(root / k / "all/done.json") for k in src}
    m, n, _ = [v[0] for v in src.values()]
    if not (
        h["site_choice"]
        == "714a5c8004eb694c004bd102ce609a25a8f2dc5129c3b4858f5d55bfc3f13319"
        and h["neutral_grade"] == NEUTRAL
        and m["sources"]["typed_construction"] == h["typed_construction"] == STAMP
        and m["paired"] == n["paired"] == digest(paired / "paired.json")
        and n["refs"] == digest(refs)
        and m["plan"] == digest(Path("docs/site-choice.md"))
    ):
        raise ValueError("Missing controls")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "sources": h,
        "plan": m["plan"],
        "helpers": {
            **m["helpers"],
            **n["helpers"],
            **signature(
                (
                    *FILES.values(),
                    "audit_construction_anchor",
                    "minimum_seam_radius",
                    "seam_reach",
                    "score_rule_recovery",
                    "guard_cut_geometry",
                    "stitch_topology",
                )
            ),
        },
    }
    out = root / "site_grade"
    if published:
        prev, f = inputs(out, "all", Path(__file__).stem)
        t = tables([checked(out, f, i) for i in range(1, 501)])
        if prev != stamp or any(
            render(v) != q.read_bytes()
            for k, v in t.items()
            for q in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Published tables drifted")
        print("Verified gather-site screening")
        return
    refs_all = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        sig = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        a, b, c = [checked(root / k, f, i) for k, (_, f) in src.items()]
        if not (
            a["input"]["draw"] == b["input"]["draw"] == c["input"]["draw"]
            and a["input"]["typed_construction"] == sig["typed_construction"]
        ):
            raise ValueError("Wrong design")
        r = evaluate(a, b, c, expected(*reference(refs_all[i - 1])))
        rows.append({"rank": i, "input": sig, **r})
        if i % 50 == 0:
            print("graded", i, flush=True)
    seal(out, stamp, rows, first, {} if first else tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
