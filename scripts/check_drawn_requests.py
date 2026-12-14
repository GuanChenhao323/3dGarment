"""Remeasure solved drawings and test incidence obstructions before geometric matching."""

import argparse
import json
from pathlib import Path

import networkx as nx
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from predict_stitch_program import digest, read, record_json
from score_anonymous_beam import shape
from score_coupled_images import cohort, displacement
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual
from stitch_topology import structure

from sewable.gen.stitch_program import compact

ARMS = ("equal", "constant", "original", "closed")
FIELDS = (
    "valid",
    "complete",
    "verified",
    "joint",
    "self",
    "self_complete",
    "self_verified",
    "self_joint",
    "own_over",
    "own_total",
    "own_gathers_over",
    "own_equal_over",
    "pinned_directed",
    "pinned_both",
)


def topology(stitches):
    # Unstitched panels are irrelevant to the complete-stitch prerequisite.
    g = nx.MultiGraph()
    for a, b, *_ in stitches:
        g.add_edge(a[0], b[0])
    return g


def compatible(a, b):
    return (
        a.number_of_edges() == b.number_of_edges()
        and sorted(dict(a.degree).values()) == sorted(dict(b.degree).values())
        and nx.is_isomorphic(a, b)
    )


def structure_loss(d, g, ref):
    target = topology(structure(json.loads(ref["geometry_text"]))[1])

    def flags(seams):
        pred = topology(seams)
        return (
            int(pred.number_of_edges() == target.number_of_edges()),
            int(compatible(pred, target)),
        )

    scores = [flags(shape(beam["actions"])[1]) for beam in d["beam"]]
    result = {
        "beam_count": max((v[0] for v in scores), default=0),
        "beam_graph": max((v[1] for v in scores), default=0),
    }
    if d["entry"]["status"] != "ok":
        return dict(**result, failure="rejected")
    obj = d["entry"]["drafts"]["free"]["geometry"]
    count, graph = flags(obj["stitches"])
    if scores[d["pick"]] != (count, graph):
        raise ValueError("Different chosen plan")
    full = g["scores"]["fixed"]["complete"]
    if full and not graph:
        raise ValueError("Complete transfer without equal incidence")
    return dict(
        **result,
        failure="count"
        if not count
        else "graph"
        if not graph
        else "incomplete"
        if not full
        else "complete",
    )


def inspect(p, path, ops, score, truth, pinned, full):
    if not score["valid"]:
        if path["status"] == "ok":
            raise ValueError("Different status")
        return dict.fromkeys(FIELDS, 0)
    if path["status"] != "ok" or sorted(pair(*x[1:3]) for x in ops) != sorted(
        pair(s.a, s.b) for s in p.stitches
    ):
        raise ValueError("Missing generated request")
    q = restore(p, **path["step"])
    if (
        displacement(p, q) > 10.00001
        or sum(int(residual(q, t) > 3) for t in truth) != score["over"]
    ):
        raise ValueError("Failed projection replay")
    failures = [i for i, t in enumerate(ops) if residual(q, t) > 3]
    ok = int(bool(ops) and not failures)
    ref = int(full and all(residual(q, t) <= 3 for t in pinned))
    joint = score["joint"]
    return {
        "valid": 1,
        "complete": score["complete"],
        "verified": score["verified"],
        "joint": joint,
        "self": ok,
        "self_complete": ok * score["complete"],
        "self_verified": ok * score["verified"],
        "self_joint": ok * joint,
        "own_over": len(failures),
        "own_total": len(ops),
        "own_gathers_over": sum(ops[j][0] == "gather" for j in failures),
        "own_equal_over": sum(ops[j][0] == "seam_equal" for j in failures),
        "pinned_directed": ref,
        "pinned_both": ok * ref,
        "indices": failures,
    }


def compute(d, g, r, c, ref):
    result = structure_loss(d, g, ref)
    e = d["entry"]
    result.update(support=g["support"], gathers=g["gathers"])
    if result["failure"] == "rejected":
        return dict(**result, arms={m: dict.fromkeys(FIELDS, 0) for m in ARMS})
    z = {}
    anchor = g["proof"]["free"]["initial"]["ops"]
    for stage in ("free", "closed"):
        owner = "free" if stage == "free" else e["owners"]["learned"]
        p, _, err = parse_output(compact(e["drafts"][owner]["geometry"]), "geometry")
        if err:
            raise ValueError("Stale geometry")
        data = r["results"][stage]
        proof = data["proof"]
        req = proof["requests"]["original"]
        path = proof["paths"]["original"]
        truth = g["proof"][owner]["initial"]["ops"]

        def evaluate(step, ops, score, p=p, truth=truth):
            return inspect(
                p, step, ops, score, truth, anchor, result["failure"] == "complete"
            )

        k = "original" if stage == "free" else "closed"
        z[k] = evaluate(path, req, data["scores"]["original"])
        if stage == "free":
            equal = [["seam_equal", s.a, s.b] for s in p.stitches]
            post = g["scores"]["post"]
            correct = int(all(t[0] == "seam_equal" for t in truth))
            z["equal"] = evaluate(
                e["steps"]["post"], equal, dict(post, joint=post["verified"] * correct)
            )
            fixed = [[*t[:3], 1.1] if t[0] == "gather" else t for t in req]
            z["constant"] = evaluate(c.get("step", path), fixed, c["constant"])
    return dict(**result, arms=z)


def tables(rows):
    scores = []
    loss = []
    for tag in ("all", "seen", "unseen", "none", "modal", "other"):
        seq = [r for r in rows if tag in ("all", r["support"], r["gathers"])]
        if not seq:
            continue
        for m in ARMS:
            z = {k: sum(r["arms"][m][k] for r in seq) for k in FIELDS}
            scores.append(dict(support=tag, method=m, n=len(seq), **z))
        for k in ("rejected", "count", "graph", "incomplete", "complete"):
            group = [r for r in seq if r["failure"] == k]
            loss.append(
                {
                    "support": tag,
                    "stage": k,
                    "n": len(group),
                    "beam_count": sum(r["beam_count"] for r in group),
                    "beam_graph": sum(r["beam_graph"] for r in group),
                }
            )
    return {"scores.csv": scores, "strata.csv": loss}


def run(paired, refs, draw, grade, readout, constant, out, first):
    roots = (draw, grade, readout, constant)
    meta = [read(x / "protocol.json") for x in roots]
    seals = [read(x / "all/done.json") for x in roots]
    hashes = [digest(x / "all/done.json") for x in roots]
    for root, info, s in zip(roots, meta, seals, strict=True):
        if signature(info["helpers"]) != info["helpers"] or s["source"] != digest(
            root / "protocol.json"
        ):
            raise ValueError("Stale archive")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta[-1]["sources"][:2] != [hashes[0], hashes[2]]
        or meta[2]["sources"] != hashes[:2]
        or meta[1]["source"] != hashes[0]
        or meta[0]["paired"] != digest(paired / "paired.json")
        or meta[1]["refs"] != digest(refs)
    ):
        raise ValueError("Wrong linkage")
    cases = cohort(paired, refs)
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "sources": hashes,
            "helpers": signature(
                (
                    "free_boundary_lengths",
                    "score_anonymous_beam",
                    "stitch_topology",
                    "score_coupled_images",
                    "score_stitch_program",
                    "draw_port_stream",
                    "repair_rectangular_panels",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else read(out / "first/done.json")
    files = {}
    data = []
    for i in range(113, 121 if first else 501):
        name = f"case_{i:03d}.json"
        d, g, r, c = [checked(roots[j], seals[j]["files"], i) for j in range(4)]
        ref = cases[i - 1]
        if (
            g["input"] != seals[0]["files"][name]
            or not r["design"] == g["design"] == c["design"] == ref["design_id"]
        ):
            raise ValueError("Unpaired rows")
        if pilot and i <= 120:
            row = checked(out, pilot["files"], i)
        else:
            row = {"rank": i, "source": stamp, "result": compute(d, g, r, c, ref)}
            record_json(out / name, json.loads(compact(row)))
        files[name] = digest(out / name)
        data.append(row["result"])
    finish(out, "first" if first else "all", files, tables(data))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "draw", "grade", "readout", "constant", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
