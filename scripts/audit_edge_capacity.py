"""Privileged fixed-contour capacity. Never release target assignments to the generator."""

import argparse
import json
from collections import Counter
from pathlib import Path

from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from cross_closure_rules import NAMES, POLICIES, drawings
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_closure_rules import bound
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from score_stitch_program import matched_ops, parse_output, reference
from seam_fragments import signature

from sewable.core.pattern import Stitch
from sewable.eval.metrics import match_edges, match_panels
from sewable.eval.sewability import intent_transfer
from sewable.gen.stitch_program import compact

ROOTS = (*NAMES, "grade_closure_rules")
STAGES = (
    "rejected",
    "short_panels",
    "short_edges",
    "panel_assignment",
    "edge_assignment",
    "change_count",
    "change_occupancy",
    "change_partner",
    "complete",
)
REASONS = ("panel", "edge", "inactive", "partner", "matched")
KINDS = ("all", "seam_equal", "ease", "modal", "nonmodal")
FIELDS = (
    "absent",
    "splits",
    "one_split",
    "extra_panels",
    "same_panels",
    "same_sizes",
    "target",
    "available",
    "matched",
    "added",
    "removed",
    "within",
    "cut",
)


def shortage(sizes, degrees):
    # Matching largest to largest minimizes total positive deficits (uncrossing).
    x = sorted(sizes, reverse=True)
    y = sorted(degrees, reverse=True)
    if any(n <= 0 for n in x + y):
        raise ValueError("Use only sewn target panels and positive panel capacities")
    return max(0, len(y) - len(x)), sum(max(0, b - a) for a, b in zip(x, y))


def endpoints(links):
    z = [q for k in links for q in k]
    if len(z) != len(set(z)):
        raise ValueError("Repeated seam endpoint")
    return set(z)


def reason(key, panel, inv, used, links):
    a, b = key
    if a[0] not in panel or b[0] not in panel:
        return "panel"
    if a not in inv or b not in inv:
        return "edge"
    if inv[a] not in used or inv[b] not in used:
        return "inactive"
    return "matched" if pair(inv[a], inv[b]) in links else "partner"


def stage(absent, splits, mapped, deficit, covered, old, new):
    if absent:
        return "short_panels"
    if splits:
        return "short_edges"
    if deficit or not mapped:
        return "panel_assignment"
    if not covered:
        return "edge_assignment"
    if len(old) != len(new):
        return "change_count"
    if endpoints(old) != endpoints(new):
        return "change_occupancy"
    return "change_partner" if old != new else "complete"


def measure(gt, truth, d, g, m):
    cnt = Counter()
    p = parse_output(compact(d["geometry"]), "geometry")[0]
    links = {pair(s.a, s.b) for s in p.stitches}
    used = endpoints(links)
    target = {pair(s.a, s.b): s for s in gt.stitches}
    if not target or len(target) != len(gt.stitches) or len(links) != len(p.stitches):
        raise ValueError("Duplicate or empty input")
    degree = Counter(e[0] for e in endpoints(target))
    sizes = {k: len(v.edges) for k, v in p.panels.items()}
    absent, splits = shortage(sizes.values(), degree.values())
    matching = match_panels(p, gt)
    panels = {b: a for a, b, _ in matching["pairs"]}
    inv = {}
    for b, a in panels.items():
        for i, j in match_edges(p.panels[a], gt.panels[b]).items():
            inv[b, j] = (a, i)
    mapped = degree.keys() <= panels.keys()
    deficit = sum(max(0, degree[b] - sizes[a]) for b, a in panels.items())
    new = set()
    fresh = []
    for k, s in target.items():
        t = truth.seam_relation_for_stitch(s.a, s.b)
        kind = t.type
        if kind == "gather":
            kind = "modal" if abs(t.args["r"] - 1.1) <= 1e-6 else "nonmodal"
        if kind not in KINDS[1:]:
            raise ValueError("Unsupported relation")
        why = reason(k, panels, inv, used, links)
        cnt[kind, why] += 1
        cnt["all", why] += 1
        if why not in ("panel", "edge"):
            a, b = inv[tuple(s.a)], inv[tuple(s.b)]
            new.add(pair(a, b))
            fresh.append(Stitch(a, b, s.flip))
    covered = len(new) == len(target)
    st = stage(absent, splits, mapped, deficit, covered, links, new)
    prev = g["scores"][m[0] * 2]
    if (
        (covered and st not in STAGES[5:])
        or prev["complete"] != (st == "complete")
        or prev["matched"] != len(links & new)
        or cnt["all", "matched"] != prev["matched"]
    ):
        raise ValueError("Replayed correspondence changed")
    trace = g["proof"][m]["initial"]["correspondence"]
    for stitch, link in zip(p.stitches, trace, strict=True):
        if (pair(stitch.a, stitch.b) in new) != (link["source"] == "gt_match"):
            raise ValueError("Different address")
    limit = {}
    if covered:
        if st == "complete":
            limit = g["radii"][m]
        else:
            q = p.copy()
            q.stitches = fresh
            graph, info = intent_transfer(q, gt, truth, matching=matching)
            ops = matched_ops(graph)
            if len(ops) != len(target) or info["n_declared"]:
                raise ValueError("Incomplete oracle reconstruction")
            limit = bound(q, ops)
    stats = {
        "absent": absent,
        "splits": splits if not absent else 0,
        "one_split": int(not absent and splits == 1),
        "extra_panels": int(len(p.panels) > len(gt.panels)),
        "same_panels": int(len(p.panels) == len(gt.panels)),
        "same_sizes": int(
            sorted(sizes.values()) == sorted(len(v.edges) for v in gt.panels.values())
        ),
        "target": len(target),
        "available": len(new),
        "matched": len(links & new),
        "added": len(new - links),
        "removed": len(links - new),
        "within": limit.get("within", 0),
        "cut": limit.get("cut", 0),
    }
    return {
        "stage": st,
        "stats": stats,
        "assignment": panels,
        "inverse": [[k, v] for k, v in sorted(inv.items())],
        "ops": [[s.a, s.b, s.flip] for s in fresh],
        "radius": limit.get("radius"),
        "counts": {k: {w: cnt[k, w] for w in REASONS} for k in KINDS},
    }


def report(rows):
    t = []
    seams = []
    for support, sub in (("all", rows), ("unseen", [r for r in rows if r["unseen"]])):
        for m in POLICIES:
            part = [r["result"][m] for r in sub]
            for st in STAGES:
                seq = [z for z in part if z["stage"] == st]
                t.append(
                    {
                        "support": support,
                        "method": m,
                        "stage": st,
                        "n": len(seq),
                        **{k: sum(r["stats"].get(k, 0) for r in seq) for k in FIELDS},
                    }
                )
            for k in KINDS:
                seams.append(
                    {
                        "support": support,
                        "method": m,
                        "kind": k,
                        **{
                            w: sum(
                                r["counts"][k][w]
                                for r in part
                                if r["stage"] != "rejected"
                            )
                            for w in REASONS
                        },
                    }
                )
    return {"capacity.csv": t, "composition.csv": seams}


def run(paired, refs, roots, out, first):
    meta, h = zip(
        *(inputs(r, "all", n) for r, n in zip(roots, ROOTS, strict=True)), strict=True
    )
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta[2]["inputs"][:2] != [digest(r / "protocol.json") for r in roots[:2]]
        or meta[2]["refs"] != digest(refs)
        or meta[0]["paired"] != digest(paired / "paired.json")
    ):
        raise ValueError("Wrong split")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "paired": meta[0]["paired"],
            "refs": meta[2]["refs"],
            "inputs": [digest(r / "all/done.json") for r in roots],
            "helpers": {
                **meta[2]["helpers"],
                **signature(
                    (
                        *ROOTS,
                        "cross_closure_rules",
                        "compare_visible_repairs",
                        "score_stitch_program",
                    )
                ),
            },
        },
    )
    pilot = {} if first else inputs(out, "first", "audit_edge_capacity")[1]
    rows = []
    files = {}
    stamp = digest(out / "protocol.json")
    for i, ref in enumerate(cohort(paired, refs)[: 8 if first else 500], 1):
        f = f"case_{i:03d}.json"
        hh = [v[f] for v in h]
        if not first and i <= 8:
            row = checked(out, pilot, i)
            if row["input"] != hh:
                raise ValueError("Pilot changed")
        else:
            d, s, g = [checked(p, v, i) for p, v in zip(roots, h, strict=True)]
            if g["input"][:2] != hh[:2]:
                raise ValueError("Wrong pair")
            answer = reference(ref)
            result = {}
            for m, arm in drawings(d, s).items():
                obj = arm["drawing"]
                if obj["status"] == "ok":
                    result[m] = measure(*answer, obj, g, m)
                else:
                    if not g["scores"][m[0] * 2]["generation_rejected"]:
                        raise ValueError("Lost generation")
                    result[m] = {"stage": "rejected", "stats": {}}
            row = {
                "rank": i,
                "input": hh,
                "source": stamp,
                "unseen": g["unseen"],
                "result": result,
            }
            record_json(out / f, json.loads(compact(row)))
        files[f] = digest(out / f)
        rows.append(row)
        if i <= 8 or i % 25 == 0:
            print(i, flush=True)
    finish(out, "first" if first else "all", files, report(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs"):
        ap.add_argument(k, type=Path)
    ap.add_argument("roots", type=Path, nargs=len(ROOTS))
    ap.add_argument("out", type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
