"""Necessary motion-region tests for independent requests on a frozen correspondence."""

import argparse
import math
from pathlib import Path

from audit_swap_contacts import ORIGINS, origin
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from form_contact_contours import BUDGET, PLAN
from grade_contact_contours import FORM, LOCK, PRED
from paired_program_peers import archive
from predict_stitch_program import digest
from score_coupled_images import cohort
from score_stitch_program import matched_ops, parse_output, reference
from seam_fragments import signature
from seam_reach import floor_error, impossible, length_interval, locked, vertices
from summarize_contact_swap import graph, score

from sewable.core.geometry import Arc, CubicBezier, Line, QuadBezier
from sewable.eval.sewability import intent_transfer

DOC = Path("docs/contact-contour-reach.md")
REGIONS = ("local", "incoming", "neighbors", "all", "formed")


def stretch(edge):
    # Grant independent L1 balls to the endpoints, then another 10 mm each
    # with controls fixed. Positive quadrature integrates each absolute
    # endpoint basis derivative to one. Release arcs to avoid clamp effects.
    if isinstance(edge, Arc) or edge.chord() < 1e-7:
        return 0.0, math.inf
    if not isinstance(edge, (Line, QuadBezier, CubicBezier)):
        raise TypeError("Unknown edge")
    a, b = length_interval(Line(edge.pts[0], edge.pts[-1]), BUDGET, BUDGET)
    ratio = edge.length() / edge.chord()
    return max(0.0, ratio * a - 20), ratio * b + 20


def exclusions(p, ops, new):
    pins = locked(p)
    movable = {}
    fixed = {}
    adj = set(new)
    for op in ops:
        if origin(op, new) == "crossing":
            adj.update(x[0] for x in op[1:3])
        for ref in op[1:3]:
            k = tuple(ref)
            edge = p.edge(k)
            fixed[k] = length_interval(
                edge, *(0 if v in pins else 10.0 for v in vertices(p, k))
            )
            movable[k] = stretch(edge)
            if movable[k][0] > fixed[k][0] + 1e-6 or movable[k][1] < fixed[k][1] - 1e-6:
                raise ValueError("Expansion lost a local interval")

    def blocked(names):
        def interval(ref):
            return (movable if ref[0] in names else fixed)[tuple(ref)]

        return {
            i
            for i, op in enumerate(ops)
            if floor_error(op, interval(op[1]), interval(op[2])) > 3.000001
        }

    result = [blocked(ns) for ns in (set(), new, adj, set(p.panels))]
    if not (
        result[0] == impossible(p, ops)
        and result[0] >= result[1] >= result[2] >= result[3]
    ):
        raise ValueError("Non-nested regions")
    return result


def run(root, data, refs, first):
    src = [
        (root / "contact_swap", "plan_contact_swap", PRED),
        (root / "contact_grade", "grade_contact_swap", LOCK),
        (root / "contact_contours", "form_contact_contours", FORM),
    ]
    files = []
    helpers = {}
    for path, code, h in src:
        meta, f = inputs(path, "all", code)
        if (
            digest(path / "all/done.json") != h
            or (h == LOCK and meta["refs"] != digest(refs))
            or (h == FORM and meta["plan"] != digest(PLAN))
        ):
            raise ValueError("Archive drift")
        files.append(f)
        helpers.update(meta["helpers"])
    truth = cohort(data, refs)
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {
            **helpers,
            **signature(
                tuple(c for _, c, _ in src)
                + (
                    "grade_contact_contours",
                    "summarize_contact_swap",
                    "seam_reach",
                    "solve_local_seam_graph",
                )
            ),
        },
        "plan": digest(DOC),
        "refs": digest(refs),
        "sources": [h for _, _, h in src],
    }

    def evaluate(i, name):
        a, r, b = [
            checked(path, f, i) for (path, _, _), f in zip(src, files, strict=True)
        ]
        sig = [f[name] for f in files]
        if r["input"][:2] != b["input"] or r["input"][0] != sig[0]:
            raise ValueError("Design mismatch")
        rec = a["hosts"]["program"]
        k = rec["choices"]["free"]
        out = {"input": sig}
        if k == "host" or not score(r, "free")["complete"]:
            return out
        entry = rec["edits"][k]
        new = set(entry["new"])
        p = parse_output(entry["text"], "program")[0]
        mapping, _ = intent_transfer(p, *reference(truth[i - 1]))
        ops = matched_ops(mapping)
        if len(ops) != len(p.stitches) or len(ops) != score(r, "free")["n_gt"]:
            raise ValueError("Incomplete transfer")
        regions = exclusions(p, ops, new)
        key = b["owners"]["emitted"]
        formed = (
            p
            if key == "free"
            else parse_output(b["results"][key]["text"], "program")[0]
        )
        after = impossible(formed, ops)
        if not regions[1] <= after:
            raise ValueError("Observed construction exceeded bound")
        regions.append(after)
        out.update(
            lost=int(score(r, "host")["verified"] > score(r, "free")["verified"]),
            gain=int(
                graph(r, "program", "free")["compatible"]
                > graph(r, "program", "host")["compatible"]
            ),
            blocked={
                m: {
                    k: [j for j in sorted(ids) if origin(ops[j], new) == k]
                    for k in ORIGINS
                }
                for m, ids in zip(REGIONS, regions, strict=True)
            },
        )
        return out

    rows = archive(root / "contour_reach", stamp, first, evaluate)
    print("Complete changes", sum("blocked" in r for r in rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "data", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
