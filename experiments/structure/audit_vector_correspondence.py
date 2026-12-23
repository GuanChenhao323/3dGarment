"""Separate failed graph recovery from failed geometric assignment on the Vector generator."""

import argparse
import json
from collections import Counter
from pathlib import Path

from audit_edge_capacity import endpoints, pair, shortage, stage
from check_plan_evidence import render
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_prefix_beam import compare
from score_stitch_program import parse_output, reference
from stitch_topology import structure

from experiments.structure import grade_generator_fallback as old
from sewable.eval.metrics import match_edges, match_panels
from sewable.gen.stitch_program import compact

SPEC = Path("docs/vector-correspondence.md")
STUDY = "audit_vector_correspondence"
ARCHIVES = {
    "draw": old.src.DRAW,
    "garments": old.VECTOR,
    "topology": "d48e612a65756d9ea5ccea28f962f305b02c5ffc95af220a54b630095cb68637",
    old.STUDY: "3766b40cb43d3977b4c245a6425ed094989268e23314d7ba14aa723564200859",
    "port_panels/graph_reserve_grade": "05da19c0a90d5705284d79a50fa0de7babdf0fc32d069a48844bb5a1efa69001",
}


def mismatch(x):
    if not x["panels"] and not x["stitches"]:
        return "both_counts"
    for k in (
        "panels",
        "stitches",
        "incidence",
        "sewn_order",
        "oriented",
        "collapsed",
        "exact",
    ):
        if not x[k]:
            return k
    return "none"


def assignment(p, gt, prior, trace):
    links = {pair(s.a, s.b) for s in p.stitches}
    target = {pair(s.a, s.b) for s in gt.stitches}
    degree = Counter(e[0] for e in endpoints(target))
    sizes = {k: len(v.edges) for k, v in p.panels.items()}
    absent, splits = shortage(sizes.values(), degree.values())
    panels = {b: a for a, b, _ in match_panels(p, gt)["pairs"]}
    inv = {
        (b, j): (a, i)
        for b, a in panels.items()
        for i, j in match_edges(p.panels[a], gt.panels[b]).items()
    }
    mapped = degree.keys() <= panels.keys()
    deficit = sum(max(0, degree[b] - sizes[a]) for b, a in panels.items())
    new = {pair(inv[a], inv[b]) for a, b in target if a in inv and b in inv}
    st = stage(absent, splits, mapped, deficit, len(new) == len(target), links, new)
    if (
        len(links) != len(p.stitches)
        or len(target) != len(gt.stitches)
        or prior["complete"] != (st == "complete")
        or prior["matched"] != len(links & new)
    ):
        raise ValueError("Changed geometric match")
    for s, v in zip(p.stitches, trace, strict=True):
        if (pair(s.a, s.b) in new) != (v["source"] == "gt_match"):
            raise ValueError("Wrong seam")
    return st


def audit(raw, g, top, comparison, mask, signatures, ref):
    if (
        g["input"][:2] != signatures[:1] + signatures[2:3]
        or top["tags"] != g["tags"]
        or mask["unseen"] != comparison["unseen"]
    ):
        raise ValueError("Unaligned inputs")
    if ("new_graph" in g["tags"]) != bool(mask["novel"] and "prior" in g["tags"]):
        raise ValueError("Different novelty")
    k = raw["owners"]["joint"]
    obj = raw["drawings"][k]["entries"]["separate"]["drawing"]["geometry"]
    levels = compare(structure(obj), structure(json.loads(ref["geometry_text"])))
    saved = top["results"]["joint"]
    if not levels["valid"] or any(saved[z] != v for z, v in levels.items()):
        raise ValueError("Topology changed")
    p = parse_output(compact(obj), "geometry")[0]
    gt, _ = reference(ref)
    v = g["scores"]["joint"]
    z = comparison["scores"]
    if any(v[f] != z["vector"][f] for f in ("complete", "t2", "verified")):
        raise ValueError("Wrong grading")
    reason = assignment(p, gt, v, g["proof"][k]["initial"]["correspondence"])
    return {
        "unseen": int(mask["unseen"]),
        "novel": int(mask["novel"]),
        "legacy": int("new_graph" in g["tags"]),
        "failure": mismatch(levels),
        "alignment": reason,
        "levels": levels,
        "scores": {
            m: {f: t[f] for f in ("verified", "joint", "complete")}
            for m, t in z.items()
        },
    }


def subset(r, name):
    s = r["scores"]
    if name in ("unseen", "novel", "legacy"):
        return r[name]
    if name == "all":
        return True
    if name == "incomplete":
        return not s["vector"]["complete"]
    if name == "verified":
        return s["vector"]["verified"]
    arms = ("geometry", "program") if name == "either" else (name,)
    return not s["vector"]["verified"] and any(s[k]["verified"] for k in arms)


def summary(seq):
    return {
        "n": len(seq),
        **{
            f: sum(r["levels"][f] for r in seq)
            for f in (
                "both",
                "incidence",
                "sewn_order",
                "oriented",
                "collapsed",
                "exact",
            )
        },
        **{
            f: sum(r["scores"]["vector"][f] for r in seq)
            for f in ("complete", "verified", "joint")
        },
        "oriented_incomplete": sum(
            r["levels"]["oriented"] and r["alignment"] != "complete" for r in seq
        ),
        "exact_incomplete": sum(
            r["levels"]["exact"] and r["alignment"] != "complete" for r in seq
        ),
    }


def tables(rows):
    totals = []
    cross = []
    for tag in (
        "all",
        "unseen",
        "novel",
        "legacy",
        "incomplete",
        "verified",
        "program",
        "geometry",
        "either",
        "lookup",
    ):
        seq = [r for r in rows if subset(r, tag)]
        totals.append({"subset": tag, **summary(seq)})
        for x, y in sorted({(r["failure"], r["alignment"]) for r in seq}):
            part = [r for r in seq if r["failure"] == x and r["alignment"] == y]
            cross.append(
                {
                    "subset": tag,
                    "first_loss": x,
                    "assignment": y,
                    "n": len(part),
                    "verified": sum(r["scores"]["vector"]["verified"] for r in part),
                    "joint": sum(r["scores"]["vector"]["joint"] for r in part),
                }
            )
    if [v["n"] for v in totals[:8]] != [500, 111, 42, 34, 316, 115, 8, 13] or [
        totals[0][k]
        for k in ("both", "incidence", "oriented", "exact", "complete", "joint")
    ] != [325, 316, 301, 177, 184, 91]:
        raise ValueError("Changed totals")
    return {"vector_correspondence.csv": totals, "vector_first_loss.csv": cross}


def run(root, paired, refs, published):
    private(root)
    archives = [(root / d, old.src.orig.bind(root / d, h)) for d, h in ARCHIVES.items()]
    if (
        digest(paired / "geometry.val.jsonl") != old.src.IMAGES
        or digest(refs) != read(root / old.STUDY / "protocol.json")["refs"]
    ):
        raise ValueError("Changed split")
    targets = cohort(paired, refs)
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "archives": ARCHIVES,
        "refs": digest(refs),
    }
    if not published:
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Protocol changed")
    for part, n in (("first", 8), ("all", 500)):
        if published:
            old.base.check(out, part)
        if part == "all":
            old.base.check(out, "first")
        files = {}
        rows = []
        for i in range(1, n + 1):
            f = out / f"case_{i:03d}.json"
            payload = audit(
                *[checked(d, ff, i) for d, ff in archives],
                [ff[f.name] for d, ff in archives],
                targets[i - 1],
            )
            obj = {"rank": i, "source": digest(out / "protocol.json"), **payload}
            if not published and (part == "first" or i > 8):
                record_json(f, obj)
            if read(f) != obj:
                raise ValueError("Changed grade")
            files[f.name] = digest(f)
            rows.append(obj)
        reports = tables(rows) if part == "all" else {}
        if not published:
            finish(out, part, files, reports)
        old.base.check(out, part)
        for name, t in reports.items():
            if render(t) != (out / part / name).read_bytes() or (
                published and render(t) != Path("reports", name).read_bytes()
            ):
                raise ValueError("Stale table")
        print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "paired", "refs"):
        p.add_argument(name, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
