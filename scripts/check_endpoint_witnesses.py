"""Pass every recovered target witness through cut, transfer and rematching checks."""

import argparse
import json
from pathlib import Path

import numpy as np
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, read, record_json
from prune_endpoint_motion import retract
from rematch_coupled_images import audit
from score_coupled_images import cohort, displacement, records
from score_stitch_program import checked as check
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from shared_endpoint_bound import worst

from sewable.eval.sewability import intent_transfer, t2_from_report
from sewable.gen.stitch_program import compact
from sewable.gen.train import target_of


def interpolate(origin, end, ops):
    """Bisection keeps a feasible upper bracket, without assuming a unique crossing."""
    if worst(origin, ops) <= 3 or worst(end, ops) > 3:
        raise ValueError("Need a transition")
    lo, hi = 0.0, 1.0
    q = end
    for _ in range(20):
        t = (lo + hi) / 2
        mid = origin.copy()
        for k, panel in mid.panels.items():
            panel.vertices[:] = (1 - t) * origin.panels[k].vertices + t * end.panels[
                k
            ].vertices
            panel.sync_edges()
        if worst(mid, ops) <= 2.99999:
            q = mid
            hi = t
        else:
            lo = t
    return q


def grade(ref, doc, old, margin, proof):
    origin, ops, err = parse_output(target_of(doc), "program")
    gt, graph = reference(ref)
    intent, info = intent_transfer(origin, gt, graph)
    target = old["proof"]["target"]
    if (
        err
        or compact(info["per_stitch"]) != compact(target["initial"])
        or ops != target["methods"]["original"]["ops"]
    ):
        raise ValueError("Different reference")
    end = origin.copy()
    for name, j, u in proof["moves"]:
        end.panels[name].vertices[j] += np.array(u)
    for panel in end.panels.values():
        panel.sync_edges()
    prev = origin.copy()
    old_method = target["methods"]["original"]
    row = margin["states"]["original"]
    src = (
        margin["proof"]["original"]
        if row["moved"]
        else target["methods"][old_method["owner"]]
    )
    for name, v in src["vertices"].items():
        prev.panels[name].vertices[:] = v
        prev.panels[name].sync_edges()
    short = interpolate(origin, end, ops)
    states = {}
    for k, q in (
        ("prior", prev),
        ("witness", end),
        ("short", short),
        ("retracted", retract(origin, short, ops)),
    ):
        report, _, seen = check(q, intent)
        post, trace = audit(q, gt, graph, info["per_stitch"])
        t2 = int(len(seen) == len(ops) and t2_from_report(report))
        stable = int(post["same_match"] == len(ops))
        cut = int(report["summary"]["T1"]["status"] == "fail")
        radius = displacement(origin, q)
        directed = int(worst(q, ops) <= 3)
        if radius > 10.000001 or directed != int(k != "prior"):
            raise ValueError("Failed witness")
        verified = int(directed and t2 and not cut and post["post_directed"] and stable)
        scores = {
            "directed": directed,
            "t2": t2,
            "stable": stable,
            "t1_fail": cut,
            "verified": verified,
            "radius_um": round(1000 * radius),
            "iou_ppm": post["iou_ppm"],
            "f1_ppm": post["f1_ppm"],
            "cd_um": post["cd_um"],
        }
        if k == "prior" and any(
            scores[j] != row["after"][j]
            for j in ("t2", "verified", "t1_fail", "iou_ppm", "f1_ppm")
        ):
            raise ValueError("Baseline drift")
        states[k] = {
            "scores": scores,
            "post": trace,
            "vertices": {n: p.vertices.tolist() for n, p in q.panels.items()},
        }
    return states


def run(paired, refs, target, margin, archive, out):
    inputs = read(archive / "protocol.json")
    sealed = read(archive / "all/done.json")
    src = read(target / "all.json")
    prev = read(margin / "all/done.json")
    docs = paired / "program.val.jsonl"
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or signature(inputs["helpers"]) != inputs["helpers"]
        or inputs["sources"][:2]
        != [digest(target / "all.json"), digest(margin / "all/done.json")]
        or sealed["source"] != digest(archive / "protocol.json")
        or read(target / "protocol.json")["source"] != digest(docs)
    ):
        raise ValueError("Changed inputs")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "source": digest(archive / "all/done.json"),
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "rematch_coupled_images",
                    "score_stitch_program",
                    "score_coupled_images",
                    "shared_endpoint_bound",
                    "prune_endpoint_motion",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    rows = []
    for i, (ref, doc) in enumerate(
        zip(cohort(paired, refs), records(docs), strict=True), 1
    ):
        name = f"target_{i:03d}.json"
        r = read(archive / name)
        if (
            r["rank"] != i
            or r["source"] != sealed["source"]
            or digest(archive / name) != sealed["files"][name]
        ):
            raise ValueError("Bad row")
        proof = r["data"]["target"]["reference"]
        if proof["status"] != "witness":
            continue
        f = target / f"case_{i:04d}.json"
        old = read(f)
        if digest(f) != src["files"][f.name] or old["design"] != ref["design_id"]:
            raise ValueError("Wrong design")
        states = grade(ref, doc, old, checked(margin, prev["files"], i), proof)
        record_json(
            out / name,
            json.loads(compact({"rank": i, "source": stamp, "states": states})),
        )
        files[name] = digest(out / name)
        rows.append(states)
    if len(rows) != 8:
        raise ValueError("Missing witness")
    table = []
    for m in ("prior", "witness", "short", "retracted"):
        seq = [r[m]["scores"] for r in rows]
        z = {k: sum(row[k] for row in seq) for k in seq[0]}
        for k in ("radius_um", "iou_ppm", "f1_ppm", "cd_um"):
            z[k] = round(z[k] / len(seq))
        table.append(dict(method=m, n=len(seq), **z))
    finish(out, "all", files, {"scores.csv": table})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "target", "margin", "archive", "out"):
        ap.add_argument(k, type=Path)
    run(**vars(ap.parse_args()))
