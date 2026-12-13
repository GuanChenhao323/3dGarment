"""Hold correspondence fixed before closure to isolate feasible lengths and rule compatibility."""

import argparse
import json
from pathlib import Path

from allocate_material import ARMS
from check_run_transfer import same_role
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import optimize, restore
from minimum_seam_radius import isolated
from predict_stitch_program import digest, record_json
from score_live_address import cohorts
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual

from sewable.gen.stitch_program import compact, expand

METHODS = ("free", *ARMS)


def present(z):
    return z is not None and z <= 10.00001


def radius(p, ops):
    sol = optimize(p, ops, hard=True)
    return sol["radius"] if sol is not None else None


def evaluate(p, solution, truth, ops, complete):
    predicted = {pair(*o[1:3]): o for o in ops}
    nonmodal = [
        i for i, o in enumerate(truth) if o[0] == "gather" and abs(o[3] - 1.1) > 1e-6
    ]
    directed = [
        i for i in nonmodal if same_role(predicted[pair(*truth[i][1:3])], truth[i])
    ]
    if p is None:
        if truth or ops or complete or solution["status"] != "generation_rejected":
            raise ValueError("Changed rejection")
        q = None
    else:
        if len(ops) != len(p.stitches) or len(predicted) != len(ops):
            raise ValueError("Incomplete rules")
        q = restore(p, **solution["step"])
    bad = {i for i, o in enumerate(truth) if residual(q, o) > 3}
    bad_pred = {pair(*o[1:3]) for o in ops if residual(q, o) > 3}
    both = [
        i for i in directed if i not in bad and pair(*truth[i][1:3]) not in bad_pred
    ]
    eligible = bool(complete and nonmodal)
    bounds = {}
    counts = {
        "valid": int(p is not None),
        "matched": len(truth),
        "over": len(bad),
        "predicted": len(ops),
        "own_bad": len(bad_pred),
        "nonmodal": len(nonmodal),
        "roles": len(directed),
        "hits": len(set(directed) - bad),
        "both": len(both),
        "complete": int(complete),
        "reference_pass": int(complete and not bad),
        "both_pass": int(complete and not bad and not bad_pred),
        "eligible": int(eligible),
        "eligible_pass": int(eligible and not bad),
        "eligible_both": int(eligible and not bad and not bad_pred),
        "chord": 0,
        "fixed": 0,
        "coupling": 0,
        "possible": 0,
        "own_possible": 0,
        "joint_possible": 0,
    }
    if eligible:
        moving, fixed = isolated(p, truth)
        bounds = {
            k: radius(p, v)
            for k, v in (("ref", truth), ("pred", ops), ("both", truth + ops))
        }
        feasible = present(bounds["ref"])
        consistent = present(bounds["both"])
        if (feasible and fixed) or (
            consistent and not (feasible and present(bounds["pred"]))
        ):
            raise ValueError("Contradictory capacity")
        counts.update(
            chord=int(bool(moving)),
            fixed=int(not moving and bool(fixed)),
            coupling=int(not fixed and not feasible),
            possible=int(feasible),
            own_possible=int(present(bounds["pred"])),
            joint_possible=int(consistent),
        )
    return counts, {
        "bounds": bounds,
        "bad": sorted(bad),
        "bad_pred": sorted(bad_pred),
        "both": both,
    }


def case(v, b, s, c, g, d):
    free = v["drafts"]["free"]["drawing"]
    anchor = b["proof"]["free"]["initial"]
    truth = anchor["ops"] if anchor else []
    old = c["entries"][c["owners"]["separate"]]
    path = s["paths"]["plain"]
    orth = path["entries"][path["owners"]["separate"]]
    entries = {
        "free": {"drawing": free, "solution": old["solution"]},
        "orthogonal": orth,
        **d["entries"],
    }
    base = g["scores"]["separate"]
    result = {}
    proofs = {}
    for m in METHODS:
        owner = d["owners"].get(m, m)
        if m != owner:
            result[m] = result[owner]
            proofs[m] = {"owner": owner}
            continue
        z = entries[m]
        drawing = z["drawing"]
        p = None
        if drawing["status"] == "ok":
            obj = drawing["geometry"]
            p = parse_output(compact(obj), "geometry")[0]
            if obj["stitches"] != free["geometry"]["stitches"]:
                raise ValueError("Changed pairing")
            if m != "free":
                rules = sorted(expand(obj, z["rules"]), key=lambda o: pair(*o[1:3]))
                if any(
                    not same_role(a, t)
                    or pair(*a[1:3]) != pair(*t[1:3])
                    or a[3:] != t[3:]
                    for a, t in zip(rules, old["ops"], strict=True)
                ):
                    raise ValueError("Different predicted rules")
        result[m], proofs[m] = evaluate(
            p, z["solution"], truth, old["ops"], base["complete"]
        )
    if any(
        result["free"][k] != base[k]
        for k in ("valid", "complete", "over", "matched", "nonmodal")
    ):
        raise ValueError("Changed frozen score")
    return {"counts": result, "proof": proofs}


def run(vec, base, source, common, grade, draw, out, first):
    names = (
        "draw_panel_vectors",
        "grade_panel_vectors",
        "draw_signed_feed",
        "project_common_start",
        "grade_common_start",
        "draw_allocations",
    )
    roots = (vec, base, source, common, grade, draw)
    meta, locks = zip(
        *(inputs(p, "all", n) for p, n in zip(roots, names, strict=True)), strict=True
    )
    hashes = [digest(p / "all/done.json") for p in roots]
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta[-1]["archives"][1:] != meta[3]["inputs"]
        or meta[3]["inputs"] != [hashes[0], hashes[2]]
        or meta[4]["inputs"][:4]
        != [digest(roots[j] / "protocol.json") for j in (0, 2, 3, 1)]
    ):
        raise ValueError("Mixed archives")
    _, pilot = inputs(draw, "first", names[-1])
    if len(pilot) != 8 or any(locks[-1][k] != h for k, h in pilot.items()):
        raise ValueError("Different pilot")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **meta[4]["helpers"],
                **meta[5]["helpers"],
                **signature(
                    (*names, "check_run_transfer", "minimum_seam_radius", "seam_reach")
                ),
            },
            "inputs": hashes,
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    rows = []
    for i in range(1, 9 if first else 501):
        f = f"case_{i:03d}.json"
        v, b, s, c, g, d = [checked(p, h, i) for p, h in zip(roots, locks, strict=True)]
        hh = [k[f] for k in locks]
        if (
            d["input"][1:] != c["input"]
            or c["input"] != [hh[0], hh[2]]
            or g["input"][:4] != [hh[j] for j in (0, 2, 3, 1)]
        ):
            raise ValueError("Mismatched input")
        row = {
            "source": stamp,
            "rank": i,
            "input": hh,
            **{k: g[k] for k in ("population", "unseen", "novel")},
            **case(v, b, s, c, g, d),
        }
        record_json(out / f, json.loads(compact(row)))
        files[f] = digest(out / f)
        rows.append(row)
        if i % 100 == 0:
            print(i, flush=True)
    table = []
    for tag, group in [("pilot", rows)] if first else cohorts(rows):
        for m in METHODS:
            seq = [r["counts"][m] for r in group]
            table.append(
                {
                    "support": tag,
                    "method": m,
                    "n": len(group),
                    **{k: sum(x[k] for x in seq) for k in seq[0]},
                }
            )
    finish(out, "first" if first else "all", files, {"capacity.csv": table})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("vec", "base", "source", "common", "grade", "draw", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
