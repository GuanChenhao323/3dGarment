"""Check whether a fixed image-generated contour can host the true stitches."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from check_plan_evidence import render
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_stitch_program import parse_output

from experiments.structure import projection_barriers as parent
from sewable.eval.metrics import match_edges, match_panels
from sewable.gen.stitch_program import compact

d = parent.d
old = d.old
base = d.base
STUDY = "inverse_ports"
SPEC = Path("docs/inverse-ports.md")
TAGS = ("complete", "missing_panel", "capacity", "assignment", "membership", "partners")
FIELDS = (
    "verified",
    "t2",
    "t1_fail",
    "over",
    "fixed",
    "harmed",
    "solver_failed",
    "peak_um",
    "iou_ppm",
    "f1_ppm",
    "lost",
    "reassigned",
)


def protocol(features, paired, refs):
    return {
        "code": digest(Path(__file__)),
        "source": d.protocol(features, paired, refs),
        "prior": parent.FULL,
        "plan": digest(SPEC),
    }


def endpoints(st):
    used = {x for a, b, _ in st for x in (a, b)}
    if len(used) != 2 * len(st):
        raise ValueError("Nonunique sewn endpoints")
    return used


def classify(sizes, pred, target, by_panel, inverse):
    sewn = endpoints(pred)
    required = endpoints(target)
    need = Counter(n for n, _ in required)
    if not need.keys() <= by_panel.keys():
        return "missing_panel", None
    if any(sizes[by_panel[n]] < v for n, v in need.items()):
        return "capacity", None
    if not required <= inverse.keys():
        return "assignment", None
    new = [(inverse[a], inverse[b], f) for a, b, f in target]
    if endpoints(new) != sewn:
        return "membership", new

    def pairs(st):
        return {frozenset((a, b)) for a, b, _ in st}

    if pairs(new) != pairs(pred):
        return "partners", new
    return "complete", None


def rewired(obj, wires):
    return {
        **obj,
        "meta": {**obj["meta"], "n_stitches": len(wires)},
        "stitches": [[list(a), list(b), f] for a, b, f in wires],
    }


def project(obj, ref, truth):
    start, tr, p = old.initial({"status": "ok", "geometry": obj}, *truth, None)
    if not start["complete"] or start["f1_ppm"] != 1000000:
        raise ValueError("Wiring did not transfer")
    trace = old.as_trace(tr)
    ctx = old.mapping_of(p, ref, trace)
    target = old.expected(*truth)
    declared = old.declarations(p, trace["oracle"])
    equal = old.declarations(p, [])
    scores = {}
    detail = {"initial": tr}
    for name, ops in (("equal", equal), ("declared", declared)):
        sol = old.attempt(p, ops, True, True)
        z, q, proof = old.geometry(p, ctx, trace, start, old.failures(p), sol, 0)
        v = old.program(q, z, declared, target, obj["stitches"], trace, 0)
        if not v["full_rule"] or v["joint"] != v["verified"] or v["peak_um"] > 10000:
            raise ValueError("Independent scoring drift")
        scores[name] = {k: v[k] for k in FIELDS}
        detail[name] = {"solution": sol, "post": proof}
    return scores, detail


def rows(features, root, paired, refs, ids):
    src = d.s.sources(features, root, paired)
    earlier = d.s.verify(root / d.STUDY, parent.FULL)
    if read(earlier[0] / "protocol.json") != d.protocol(features, paired, refs):
        raise ValueError("Changed S44")
    truth = cohort(paired, refs)
    for i in ids:
        prev = checked(*earlier, i)
        head, entry, _, files, _ = d.s.case(src, i)
        if prev["head"] != head:
            raise ValueError("Different source")
        obj = entry["drawing"]["geometry"]
        p = parse_output(compact(obj), "geometry")[0]
        ref = truth[i - 1]
        pair = old.reference(ref)
        gt = pair[0]
        by_panel = {b: a for a, b, _ in match_panels(p, gt)["pairs"]}
        inverse = {
            (b, v): (a, u)
            for b, a in by_panel.items()
            for u, v in match_edges(p.panels[a], gt.panels[b]).items()
        }
        sizes, links = old.structure(obj)
        target = old.structure(json.loads(ref["geometry_text"]))[1]
        tag, wires = classify(sizes, links, target, by_panel, inverse)
        if (tag == "complete") != (prev["stratum"] != "incomplete"):
            raise ValueError("Original assignment changed")
        scores = {}
        detail = {}
        if wires is not None:
            scores, detail = project(rewired(obj, wires), ref, pair)
        yield {
            "rank": i,
            "input": [earlier[1][f"case_{i:03d}.json"], *files],
            "wires": wires,
            "tag": tag,
            "prior": prev["scores"]["declared"]["verified"],
            "scores": scores,
            "detail": detail,
            **{k: prev[k] for k in ("novel", "unseen", "group")},
        }


def tables(result):
    out = []
    scores = []
    for scope, n in d.g.TAGS.items():
        rows = [r for r in result if scope == "all" or r[scope]]
        if len(rows) != n or (
            scope == "all"
            and (
                sum(r["prior"] for r in rows) != 115
                or sum(r["tag"] == "complete" for r in rows) != 179
            )
        ):
            raise ValueError("Denominator drift")
        for tag in TAGS:
            a = [r for r in rows if r["tag"] == tag]
            out.append(
                {
                    "scope": scope,
                    "stage": tag,
                    "n": len(a),
                    "prior": sum(r["prior"] for r in a),
                }
            )
            if tag not in ("membership", "partners"):
                continue
            for k in ("equal", "declared"):
                other = "declared" if k == "equal" else "equal"
                scores.append(
                    {
                        "scope": scope,
                        "stage": tag,
                        "method": k,
                        "n": len(a),
                        **{
                            field: sum(r["scores"][k][field] for r in a)
                            for field in FIELDS
                        },
                        "exclusive": sum(
                            r["scores"][k]["verified"]
                            and not r["scores"][other]["verified"]
                            for r in a
                        ),
                    }
                )
    return {"inverse_ports.csv": out, "inverse_port_solves.csv": scores}


def run(features, root, paired, refs, first, published):
    private(root)
    torch.set_num_threads(1)
    if first and published:
        raise ValueError("Full replay only")
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = protocol(features, paired, refs)
    if first:
        record_json(out / "protocol.json", stamp)
    else:
        base.check(out, "first")
        if read(out / "protocol.json") != stamp:
            raise ValueError("Changed protocol")
    if published:
        base.check(out, "all")
    part = "first" if first else "all"
    ids = PILOT if first else range(1, 501)
    result = []
    files = {}
    for i, r in zip(ids, rows(features, root, paired, refs, ids), strict=True):
        f = out / f"case_{i:03d}.json"
        if i != r["rank"]:
            raise ValueError("Wrong rank")
        obj = json.loads(compact({**r, "source": digest(out / "protocol.json")}))
        if published or (not first and i in PILOT):
            if read(f) != obj:
                raise ValueError("Evidence drift")
        else:
            record_json(f, obj)
        files[f.name] = digest(f)
        result.append(r)
        if i % 50 == 0:
            print(i, flush=True)
    if not result:
        raise ValueError("No parent")
    reports = {} if first else tables(result)
    if not published:
        finish(out, part, files, reports)
    for name, table in reports.items():
        if render(table) != (out / part / name).read_bytes() or (
            published and render(table) != Path("reports", name).read_bytes()
        ):
            raise ValueError("Report drift")
    print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
