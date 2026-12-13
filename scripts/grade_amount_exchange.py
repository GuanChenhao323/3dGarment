"""Test amount transfer after generating the layout, drawings and all donor roles."""

import argparse
import json
from pathlib import Path

from check_run_transfer import same_role
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import optimize
from grade_stitch_vertex import as_trace
from guard_cut_geometry import failures
from predict_stitch_program import digest, record_json
from run_free_boundary import assess, attempt, grade, mapping_of
from score_coupled_images import cohort
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual

from sewable.gen.stitch_program import compact


def assist(p, truth, base):
    """Diagnostic. Replace only amounts at correctly predicted donor addresses."""
    lookup = {pair(*o[1:3]): o for o in truth}
    ops = []
    for op in base["ops"]:
        target = lookup.get(pair(*op[1:3]))
        if op[0] == "gather" and target and same_role(op, target):
            op = [*op[:3], target[3]]
        ops.append(op)
    if ops == base["ops"]:
        return base
    return {"ops": ops, "solution": attempt(p, ops, True, True)}


def capacity(p, ops, base):
    if not base["complete"]:
        return {}
    if len(p.stitches) != len(ops):
        raise ValueError("Partial match")
    amounts = [o for o in ops if o[0] == "gather" and abs(o[3] - 1.1) > 1e-6]
    if not amounts:
        return {}
    result = {}
    for k, v in (("all", ops), ("variable", amounts)):
        solution = optimize(p, v, hard=True)
        result[k] = None if solution is None else solution["radius"]
    return result


def score(p, q, entry, truth):
    pred = {pair(*o[1:3]): o for o in entry["ops"]}
    z = dict.fromkeys(
        (
            "variable",
            "roles",
            "request",
            "useful",
            "passed",
            "error_um",
            "failed_variable",
        ),
        0,
    )
    for o in truth:
        if o[0] != "gather" or abs(o[3] - 1.1) <= 1e-6:
            continue
        z["variable"] += 1
        ok = q is not None and residual(q, o) <= 3.0
        z["passed"] += int(ok)
        op = pred[pair(*o[1:3])]
        if same_role(op, o):
            err = p.edge(tuple(o[1])).length() * abs(1 / o[3] - 1 / op[3])
            z["roles"] += 1
            z["request"] += int(err <= 3.0)
            z["error_um"] += round(err * 1000)
            z["useful"] += int(ok)
    z["failed_variable"] = int(z["passed"] < z["variable"])
    return z


def compare(ref, v, b, g, l, x):
    d = v["drafts"]["free"]["drawing"]
    p = (
        parse_output(compact(d["geometry"]), "geometry")[0]
        if d["status"] == "ok"
        else None
    )
    tr = as_trace(b["proof"]["free"]["initial"]) if p else {"oracle": []}
    truth = tr["oracle"]
    base = g["scores"]["raw"]
    if bool(p) != bool(base["valid"]):
        raise ValueError("Wrong rejection")
    issues = failures(p) if p else set()
    entries = x["entries"].copy()
    own = entries["own"]
    oracle = assist(p, truth, own)
    entries["assisted"] = oracle
    owners = {**x["owners"], "assisted": "assisted"}
    if not g["rank"] in x["peers"] or owners[str(g["rank"])] != "own":
        raise ValueError("Self not preserved")
    cache = {}
    ctx = None
    details = {}
    scores = {}
    for m, e in entries.items():
        ev = e["solution"]
        idx = compact(ev)
        if idx not in cache:
            if ev["status"] == "ok" and p is None:
                raise ValueError("Invalid drawing")
            z, q = assess(p, ev, tr, base, issues)
            verified = 0
            proof = None
            if z["cut_directed"]:
                if ctx is None:
                    ctx = mapping_of(p, ref, tr)
                res, proof = grade(q, ctx, tr, z)
                verified = res["verified"]
            cache[idx] = (z, q, verified, proof)
        z, q, verified, proof = cache[idx]
        if z["valid"] != base["valid"] or z["matched"] != len(truth):
            raise ValueError("Changed solver availability")
        scores[m] = {
            **{
                k: z[k]
                for k in (
                    "valid",
                    "matched",
                    "complete",
                    "over",
                    "fixed",
                    "harmed",
                    "directed",
                    "cut_directed",
                )
            },
            "verified": verified,
            **score(p, q, e, truth),
        }
        if proof is not None:
            details[m] = proof
    native = scores["own"]
    if any(
        native[k] != value
        for k, value in g["scores"]["separate"].items()
        if k in native
    ):
        raise ValueError("Different baseline")
    prior = l["values"]["separate"]["variable"]
    for k, j in (
        ("roles", "role"),
        ("variable", "matched"),
        ("request", "within"),
        ("useful", "directed_pass"),
        ("passed", "passed"),
    ):
        if native[k] != prior[j]:
            raise ValueError("Different conditional population")
    if any(z["roles"] != native["roles"] for z in scores.values()):
        raise ValueError("Role changed")
    return {
        "scores": scores,
        "owners": owners,
        "peers": x["peers"],
        "reference": prior["reference"],
        "support": x["hits"],
        "proof": details,
        "assist": oracle,
        "bounds": capacity(p, truth, base),
    }


def run(paired, refs, vec, base, grade, amounts, projection, out, first):
    roots = (vec, base, grade, amounts, projection)
    names = (
        "draw_panel_vectors",
        "grade_panel_vectors",
        "grade_common_start",
        "audit_lookup_amounts",
        "project_amount_exchange",
    )
    meta, locks = zip(
        *(inputs(p, "all", k) for p, k in zip(roots, names, strict=True)), strict=True
    )
    hashes = [digest(p / "all/done.json") for p in roots]
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta[4]["paired"] != digest(paired / "paired.json")
        or meta[4]["inputs"][1:3] != meta[3]["inputs"][:2]
        or meta[4]["inputs"][3] != meta[3]["inputs"][4]
        or meta[3]["inputs"][2] != hashes[1]
        or meta[4]["inputs"][1] != hashes[0]
        or any(meta[h]["refs"] != digest(refs) for h in (1, 2, 3))
    ):
        raise ValueError("Wrong inputs")
    _, pilot = inputs(projection, "first", names[-1])
    if len(pilot) != 8 or any(locks[4][k] != h for k, h in pilot.items()):
        raise ValueError("Different pilot")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **{k: v for m in meta for k, v in m["helpers"].items()},
                **signature(names),
            },
            "inputs": hashes,
            "refs": digest(refs),
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    for i, ref in enumerate(cohort(paired, refs)[: 8 if first else 500], 1):
        f = f"case_{i:03d}.json"
        v, b, g, l, x = [checked(p, h, i) for p, h in zip(roots, locks, strict=True)]
        hh = [h[f] for h in locks]
        if (
            x["input"][1:3] != l["input"][:2]
            or x["input"][3] != l["input"][4]
            or l["input"][2] != hh[1]
            or b["input"] != hh[0]
            or g["input"][0] != hh[0]
            or g["input"][2:4] != [x["input"][2], hh[1]]
        ):
            raise ValueError("Wrong case")
        z = compare(ref, v, b, g, l, x)
        row = {
            "rank": i,
            "source": stamp,
            "input": hh,
            **{k: g[k] for k in ("population", "novel", "unseen")},
            **z,
        }
        record_json(out / f, json.loads(compact(row)))
        files[f] = digest(out / f)
        if i % 50 == 0:
            print(i, flush=True)
    if len(files) != (8 if first else 500):
        raise ValueError("Missing design")
    finish(out, "first" if first else "all", files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in (
        "paired",
        "refs",
        "vec",
        "base",
        "grade",
        "amounts",
        "projection",
        "out",
    ):
        ap.add_argument(name, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
