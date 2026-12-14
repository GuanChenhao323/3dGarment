"""Necessary structural conditions for complete seam transfer in frozen beams."""

import argparse
import json
from pathlib import Path

import networkx as nx
from beam_prefix import choices
from direct_gather_mode import finish
from draw_contact_continuations import SIZE
from draw_port_stream import checked
from measure_external_fronts import key
from predict_stitch_program import digest, read, record_json
from score_anonymous_beam import shape
from score_coupled_images import cohort
from seam_fragments import signature
from stitch_topology import contour_key, structure

LEVELS = ("count", "contacts", "unsigned", "signed")
GROUPS = ("empty", "short", "long", "links", "address", "complete")


def contacts(seams):
    g = nx.Graph()
    for (a, _), (b, _), _ in seams:
        g.add_edge(a, b, count=g.get_edge_data(a, b, {}).get("count", 0) + 1)
    return g


def level(pred, gt):
    if len(pred[1]) != len(gt[1]):
        return 0
    if not nx.is_isomorphic(
        contacts(pred[1]),
        contacts(gt[1]),
        edge_match=lambda a, b: a["count"] == b["count"],
    ):
        return 1
    if key(pred) != key(gt):
        return 2
    return 3 + int(contour_key(*pred) == contour_key(*gt))


def assess(d, g, ref):
    gt = structure(json.loads(ref["geometry_text"]))
    j = choices(d["beam"])["mean"]
    start = g["scores"]["learned"]
    n = len(gt[1])
    graphs = [shape(x["actions"]) for x in d["beam"]]
    grades = [level(p, gt) for p in graphs]
    best = max(grades, default=0)
    current = grades[j] if j is not None else 0
    if (
        d["pick"] != j
        or len(grades) > 8
        or (current == 4) != bool(g["signed"])
        or (current >= 3) != bool(g["unsigned"])
    ):
        raise ValueError("Candidate mismatch")
    count = len(graphs[j][1]) if j is not None else 0
    matched = start["matched"]
    if j is None:
        if not start["generation_rejected"]:
            raise ValueError("Missing candidate")
        group = "empty"
        reasons = []
    else:
        e = d["entry"]
        owner = e["owners"]["learned"]
        graph = structure(e["drafts"][owner]["geometry"])
        if not start["valid"] or contour_key(*graph) != contour_key(*graphs[j]):
            raise ValueError("Changed drawing")
        records = g["proof"][owner]["initial"]["correspondence"]
        reasons = [c["reason"] for c in records if c["gt"] is None]
        if count - matched != len(reasons) or not 0 <= matched <= min(n, count):
            raise ValueError("Transfer mismatch")
        if bool(start["complete"]) != (matched == n == count > 0):
            raise ValueError("Changed completeness")
        if start["complete"]:
            if current < 2:
                raise ValueError("Impossible complete transfer")
            group = "complete"
        elif count != n:
            group = "short" if count < n else "long"
        else:
            group = "links" if current == 1 else "address"
    return {
        "support": g["support"],
        "gathers": g["gathers"],
        "group": group,
        "selected": current,
        "best": best,
        "levels": grades,
        "duplicates": len(graphs) - len({contour_key(*p) for p in graphs}),
        "reference": n,
        "predicted": count,
        "matched": matched,
        "edge_missing": reasons.count("edge_unmatched"),
        "no_reference": reasons.count("no_declared_gt_seam"),
        "verified": start["verified"],
        "t2": start["t2"],
        "post_complete": start["post_complete"],
    }


def groups(rows):
    yield "all", rows
    yield "incomplete", [r for r in rows if r["group"] not in ("complete", "empty")]
    for k in GROUPS:
        yield k, [r for r in rows if r["group"] == k]
    for k in ("seen", "unseen", "other"):
        yield k, [r for r in rows if k in (r["support"], r["gathers"])]
    yield (
        "exact_incomplete",
        [r for r in rows if r["selected"] == 4 and r["group"] != "complete"],
    )
    yield (
        "unseen_incomplete",
        [
            r
            for r in rows
            if r["support"] == "unseen" and r["group"] not in ("complete", "empty")
        ],
    )


def tables(rows):
    stats = []
    for k, seq in groups(rows):
        if not seq:
            continue
        totals = {
            field: sum(r[field] for r in seq)
            for field in (
                "reference",
                "predicted",
                "matched",
                "edge_missing",
                "no_reference",
                "verified",
                "t2",
                "post_complete",
                "duplicates",
            )
        }
        if (
            totals["predicted"] - totals["matched"]
            != totals["edge_missing"] + totals["no_reference"]
        ):
            raise ValueError("Missing reason")
        stats.append(
            {
                "support": k,
                "n": len(seq),
                "plans": sum(len(r["levels"]) for r in seq),
                **totals,
                "count_gap": sum(abs(r["reference"] - r["predicted"]) for r in seq),
                **{
                    m + "_" + label: sum(r[m] >= i for r in seq)
                    for m in ("selected", "best")
                    for i, label in enumerate(LEVELS, 1)
                },
            }
        )
    return {"coverage.csv": stats}


def run(paired, refs, draw, graded, out, first):
    roots = (draw, graded)
    meta = [read(d / "protocol.json") for d in roots]
    src = [read(d / "all/done.json") for d in roots]
    for d, m, s in zip(roots, meta, src, strict=True):
        if m["helpers"] != signature(m["helpers"]) or s["source"] != digest(
            d / "protocol.json"
        ):
            raise ValueError("Changed archive")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta[0]["paired"] != digest(paired / "paired.json")
        or meta[1]["source"] != digest(draw / "all/done.json")
        or meta[1]["refs"] != digest(refs)
    ):
        raise ValueError("Different cohort")
    cases = cohort(paired, refs)
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "sources": [digest(d / "all/done.json") for d in roots],
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "stitch_topology",
                    "measure_external_fronts",
                    "score_anonymous_beam",
                    "beam_prefix",
                    "score_coupled_images",
                    "grade_role_amount",
                    "draw_role_amount",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    if not first:
        pilot = read(out / "first/done.json")
        if pilot["source"] != stamp:
            raise ValueError("Pilot drift")
    files = {}
    rows = []
    for i in range(SIZE + 1, 1 + (SIZE + 8 if first else 500)):
        name = f"case_{i:03d}.json"
        d, g = [
            checked(root, s["files"], i) for root, s in zip(roots, src, strict=True)
        ]
        inputs = [s["files"][name] for s in src]
        if g["input"] != inputs[0] or g["design"] != cases[i - 1]["design_id"]:
            raise ValueError("Wrong design")
        if not first and i <= SIZE + 8:
            row = checked(out, pilot["files"], i)
            if row["inputs"] != inputs:
                raise ValueError("Pilot inputs")
        else:
            row = dict(
                rank=i,
                design=g["design"],
                source=stamp,
                inputs=inputs,
                **assess(d, g, cases[i - 1]),
            )
            record_json(out / name, row)
        files[name] = digest(out / name)
        rows.append(row)
    finish(out, "first" if first else "all", files, tables(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "draw", "graded", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
