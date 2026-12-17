"""Partition neutral correspondence losses and audit all ordered structural maps."""

import argparse
import json
from pathlib import Path

from audit_edge_assignment import classify
from audit_sewn_order import levels
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from edge_assignment_gap import inspect
from free_boundary_lengths import restore
from grade_conditional_links import STRATA
from guard_cut_geometry import failures
from minimum_seam_radius import individual
from ordered_maps import alternatives, bounds, degrees, local_scores
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import parse_output, reference
from screen_panel_edits import accepts, lengths
from seam_fragments import signature
from seam_reach import floor_error
from stitch_topology import structure

from sewable.gen.stitch_program import compact, expand

SOURCES = {
    "draw": "draw_conditional_links",
    "neutral_joint": "project_neutral_joint",
    "neutral_grade": "grade_neutral_joint",
    "topology": "grade_conditional_links",
}
ARMS = ("interval", "separate", "ease_count")
REASONS = (
    "panels",
    "stitches",
    "degrees",
    "multiplicity",
    "panel",
    "edge",
    "tied",
    "limited",
    "complete",
)


def partition(g, t, top, raw, p, gt):
    if not top["panels"]:
        return "panels", None
    if not top["stitches"]:
        return "stitches", None
    if degrees(g) != degrees(t):
        return "degrees", None
    if not top["incidence"]:
        return "multiplicity", None
    if raw["complete"]:
        return "complete", None
    witness = inspect(p, gt)
    return classify({**top, **raw}, witness), witness


def evaluate(draw, u, n, z, ref):
    obj = draw["drawings"][draw["owners"]["joint"]]["free"]["drawing"]["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    gt, graph = reference(ref)
    g = structure(obj)
    t = structure(json.loads(ref["geometry_text"]))
    top = z["results"]["joint"]
    raw = n["scores"]["raw"]
    if any(v != top[k] for k, v in levels(g, t).items()):
        raise ValueError("Changed structure")
    reason, witness = partition(g, t, top, raw, p, gt)
    if (reason == "complete") != bool(raw["complete"]):
        raise ValueError("Complete without incidence")
    record = {
        "reason": reason,
        "witness": witness,
        "complete": raw["complete"],
        "oriented": top["oriented"],
        "exact": top["exact"],
    }
    if not top["oriented"]:
        return record
    blocks = alternatives(g, t)
    unique = int(all(len(block) == 1 and len(block[0][0]) == 1 for block in blocks))
    truth = expected(gt, graph)
    addresses = {k for a, b, _ in g[1] for k in (a, b)}
    if len(truth) != len(g[1]):
        raise ValueError("Unexpected references")
    trace = n["proof"]["initial"]["correspondence"]
    mapping = {}
    for (a, b, _), link in zip(g[1], trace, strict=True):
        if link["gt"] is not None:
            mapping[a], mapping[b] = map(tuple, link["gt"])
    if len(mapping) != 2 * raw["matched"]:
        raise ValueError("Match count changed")
    compatible = int(
        raw["complete"]
        and bounds(blocks, lambda m: [all(mapping[k] == v for k, v in m.items())])[0][0]
    )
    ranges = {v: individual(p.edge(v), 10.0) for v in addresses}

    def available(m):
        moving = fixed = True
        for a, b, _ in g[1]:
            if a not in m:
                continue
            kind, donor, val, _ = truth[tuple(sorted((m[a], m[b])))]
            if m[b] == donor:
                a, b = b, a
            op = [kind, a, b, val]
            moving &= floor_error(op, ranges[a][0], ranges[b][0]) <= 3.000001
            fixed &= floor_error(op, ranges[a][1], ranges[b][1]) <= 3.000001
        return [moving, fixed]

    (endpoint, _), (direction, _) = bounds(blocks, available)
    result = {}
    for k in ARMS:
        old = n["scores"][k]
        ops = expand(obj, u["rules"][k])
        q = restore(p, **u["solutions"][k]["step"])
        lens = lengths(q, addresses)
        own = int(accepts(ops, lens))
        clean = int(not failures(q))
        if not old["valid"] or old["self_pass"] != own or clean + old["t1_fail"] != 1:
            raise ValueError("Changed output")

        def score(m, ops=ops, lens=lens):
            return local_scores(m, ops, lens, truth)

        if raw["complete"]:
            geom, full, _ = score(mapping)
            if geom != bool(old["directed"]) or full != bool(old["full_rule"]):
                raise ValueError("Different reference semantics")
        (a, b), (c, d), (e, f) = bounds(blocks, score)
        if not a <= direction <= endpoint:
            raise ValueError("Bound excludes a real projected drawing")
        result[k] = {
            "endpoint_any": endpoint,
            "direction_any": direction,
            "possible": a,
            "robust": b,
            "rule_any": c,
            "rule_all": d,
            "joint_any": e * own * clean,
            "joint_all": f * own * clean,
            "official": old["verified"],
            "official_joint": old["joint"],
            "clean": clean,
            "own": own,
        }
        if unique and (a != b or c != d or e != f):
            raise ValueError("Inconsistent map count")
        if compatible and (old["verified"] > a or old["joint"] > e * own * clean):
            raise ValueError("Excludes a witness")
    return {**record, "scores": result, "unique": unique, "compatible": compatible}


def tables(rows):
    groups = []
    outcomes = []
    for tag, n in STRATA.items():
        data = [r for r in rows if tag in r["tags"]]
        if len(rows) == 500 and len(data) != n:
            raise ValueError("Lost rows")
        if not data:
            continue
        for label in REASONS:
            g = [r for r in data if r["reason"] == label]
            groups.append(
                {
                    "support": tag,
                    "reason": label,
                    "n": len(g),
                    "ordered": sum(r["oriented"] for r in g),
                    "exact": sum(r["exact"] for r in g),
                }
            )
        for subset in ("complete", "missing", "missing_exact", "missing_unique"):
            group = [
                r
                for r in data
                if r["oriented"]
                and (
                    bool(r["complete"]) == (subset == "complete")
                    and (subset != "missing_exact" or r["exact"])
                    and (subset != "missing_unique" or r["unique"])
                )
            ]
            if not group:
                continue
            for k in ARMS:
                outcomes.append(
                    {
                        "support": tag,
                        "subset": subset,
                        "method": k,
                        "n": len(group),
                        "unique": sum(r["unique"] for r in group),
                        "compatible": sum(r["compatible"] for r in group),
                        **{
                            key: sum(r["scores"][k][key] for r in group)
                            for key in group[0]["scores"][k]
                        },
                    }
                )
    return {"groups.csv": groups, "outcomes.csv": outcomes}


def run(root, paired, refs, first, published):
    private(root)
    out = root / "ordered_radius"
    src = {k: inputs(root / k, "all", s) for k, s in SOURCES.items()}
    m = src["neutral_grade"][0]
    hashes = {k: digest(root / k / "all/done.json") for k in src}
    if (
        m["paired"] != digest(paired / "paired.json")
        or m["refs"] != digest(refs)
        or any(hashes[k] != v for k, v in m["sources"].items())
    ):
        raise ValueError("Changed cohort")
    meta = {
        "code": digest(Path(__file__)),
        "plan": digest(Path("docs/neutral-correspondence.md")),
        "sources": hashes,
        "helpers": {
            **m["helpers"],
            **signature(
                (
                    *SOURCES.values(),
                    "ordered_maps",
                    "minimum_seam_radius",
                    "seam_reach",
                    "audit_edge_assignment",
                    "edge_assignment_gap",
                    "audit_sewn_order",
                    "match_witness",
                    "screen_panel_edits",
                    "free_boundary_lengths",
                )
            ),
        },
    }
    if published:
        old, f = inputs(out, "all", Path(__file__).stem)
        if old != meta:
            raise ValueError("Stale scores")
        rows = [checked(out, f, i) for i in range(1, 501)]
        for k, v in tables(rows).items():
            if (
                render(v) != (out / "all" / k).read_bytes()
                or render(v) != Path("reports/ordered_" + k).read_bytes()
            ):
                raise ValueError("Changed summaries")
        print("Verified correspondence tables")
        return
    old = None if first else inputs(out, "first", Path(__file__).stem)[1]
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        sig = {k: f[name] for k, (_, f) in src.items()}
        b, u, n, z = [checked(root / k, f, i) for k, (_, f) in src.items()]
        if any(sig[k] != v for k, v in n["input"].items()):
            raise ValueError("Wrong inputs")
        outcome = evaluate(b, u, n, z, truth[i - 1])
        rows.append({"rank": i, "input": sig, "tags": n["tags"], **outcome})
        if i % 50 == 0:
            print("audited", i, flush=True)
    data = tables(rows)
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", meta)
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
    for v in data.values():
        print(render([r for r in v if r["support"] == "all"]).decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--first", action="store_true")
    mode.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
