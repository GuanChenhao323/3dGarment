"""Grade sealed alternative seam addresses without moving generated geometry."""

import argparse
from pathlib import Path

from compare_vertex_transfer import inputs
from decode_jacket_headers import ARMS, folder
from direct_gather_mode import finish
from draw_port_stream import checked
from external_8b_capacity import GRADES, archived, population
from grade_external_8b import truth
from grade_jacket_headers import adjacency, sewn, streams
from jacket_edge_roles import gaps
from predict_stitch_program import digest, record_json
from score_stitch_program import parse_output
from seam_fragments import signature
from stitch_topology import decoded

from sewable.core.pattern import Stitch
from sewable.eval.metrics import match_panels, stitch_f1


def evaluate(p, g, old, drawings):
    if set(drawings) != {"length", "original", "edited"}:
        raise ValueError("Unbalanced comparisons")
    m = match_panels(p, g)
    ref = decoded(g)
    results = {}
    for k, links in {"raw": None, **drawings}.items():
        q = p.copy()
        if links is not None:
            q.stitches = [Stitch(tuple(a), tuple(b)) for a, b in links]
        graph = decoded(q)
        if len(q.stitches) != 4:
            raise ValueError("Four joins required")
        matched = stitch_f1(q, g, matching=m)["tp"]
        results[k] = {
            "matched": matched,
            "complete": int(matched == 4),
            "adjacent": int(adjacency(graph)),
            "order": int(sewn(graph) == sewn(ref)),
            "gaps": int(gaps(graph) == gaps(ref)),
        }
    if any(old[k] != v for k, v in results["raw"].items() if k != "gaps"):
        raise ValueError("Changed geometric assignment")
    return results


def tables(rows):
    scores = []
    pairs = []
    for arm in ARMS:
        data = [r["results"][arm] for r in rows]
        for k, values in data[0].items():
            totals = {f: sum(r[k][f] for r in data) for f in values}
            scores.append(
                dict(
                    support="all",
                    method=arm + "_" + k,
                    n=len(rows),
                    joins=4 * len(rows),
                    **totals,
                )
            )
            if k == "edited":
                continue
            diff = [r["edited"]["matched"] - r[k]["matched"] for r in data]
            pairs.append(
                {
                    "support": "all",
                    "method": arm + "_edited",
                    "control": arm + "_" + k,
                    "n": len(rows),
                    "higher": sum(d > 0 for d in diff),
                    "lower": sum(d < 0 for d in diff),
                    "tied": diff.count(0),
                    "delta": sum(diff),
                }
            )
    return {"scores.csv": scores, "pairs.csv": pairs}


def run(root, pred, grade, first):
    d = folder(root)
    m, files = inputs(d / "rewire", "all", "learn_jacket_pairs")
    if m["decoded"] != digest(d / "decoded.json") or m["surgery"] != digest(
        d / "surgery/all/done.json"
    ):
        raise ValueError("Wrong predictions")
    _, prior = inputs(d / "grade", "all", "grade_jacket_headers")
    cases, data = streams(root)
    external, pf = population(pred)
    _, tf = archived(grade, GRADES)
    out = d / "rewire_grade"
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "rewire": digest(d / "rewire/all/done.json"),
            "grade": digest(d / "grade/all/done.json"),
            "references": GRADES,
            "helpers": signature(
                (
                    "learn_jacket_pairs",
                    "grade_jacket_headers",
                    "jacket_edge_roles",
                    "grade_external_8b",
                    "decode_jacket_headers",
                    "stitch_topology",
                    "score_stitch_program",
                )
            ),
            "modules": {"eval/metrics": digest(Path("sewable/eval/metrics.py"))},
        },
    )
    h = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "grade_jacket_pairs")[1]
    rows = []
    saved = {}
    for j, c in enumerate(cases[: 8 if first else 16], 1):
        i = c["rank"]
        g = truth(external[i - 1], pf, grade, tf, i)
        old = checked(d / "grade", prior, j)
        new = checked(d / "rewire", files, j)
        if not old["external"] == new["external"] == i or len(g.stitches) != 4:
            raise ValueError("Wrong targets")
        row = {"source": h, "rank": j, "external": i, "results": {}}
        for arm in ARMS:
            method = arm + "_both"
            p, _, _ = parse_output(data[j - 1][method]["text"], arm)
            row["results"][arm] = evaluate(
                p, g, old["results"][method + "_raw"], new["results"][arm]
            )
        name = f"case_{j:03d}.json"
        if pilot and j <= 8 and checked(out, pilot, j) != row:
            raise ValueError("Pilot drift")
        record_json(out / name, row)
        saved[name] = digest(out / name)
        rows.append(row)
    finish(out, "first" if first else "all", saved, tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "pred", "grade"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
