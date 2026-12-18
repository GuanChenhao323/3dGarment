"""Separate structural mismatch, instruction errors and joint length feasibility."""

import argparse
import json
from collections import Counter
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import optimize, restore
from neutral_radius import evaluate as reference_bound
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort, displacement
from score_prefix_beam import compare
from score_rule_recovery import agreement, expected
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from solve_local_seam_graph import residual
from stitch_topology import structure
from verify_role_draw import BASE, METHODS

from sewable.gen.stitch_program import compact, expand

SPEC = Path("docs/role-capacity.md")
EXEC = "0deea36ece1ffe9f7dc5a8ad1679efad01c4ed419ae8fc0ff3b62cf8997f0849"
SOURCES = {
    "role_execution": "verify_role_draw",
    "role_outlines": "draw_role_pool",
    "boundary_role_pool_grade": "grade_role_pool",
}
CONTROLS = ("measured", "mode", "shift", "separate")
GROUPS = ("wrong_graph", "graph_only", "exact")
ERRORS = ("type", "donor", "amount")


def group(z):
    if not z["exact"] <= z["oriented"] <= z["incidence"]:
        raise ValueError("Non-nested topology")
    return GROUPS[z["incidence"] + z["exact"]]


def differences(stitches, links, ops, truth):
    errors = []
    seen = set()
    for i, (s, t, op) in enumerate(zip(stitches, links, ops, strict=True)):
        a, b = s[:2]
        if (
            pair(a, b) != pair(*op[1:3])
            or t["stitch"] != i
            or t["source"] != "gt_match"
        ):
            raise ValueError("Invalid complete mapping")
        ga, gb = map(tuple, t["gt"])
        key = pair(ga, gb)
        kind, donor, value, length = truth[key]
        if key in seen or donor not in key or t["type"] != kind:
            raise ValueError("Inconsistent correspondence")
        seen.add(key)
        agree = agreement(kind, value, length, op, tuple(a if ga == donor else b))
        if not agree.get("three"):
            tag = (
                "amount"
                if agree.get("side")
                else "donor"
                if agree.get("kind")
                else "type"
            )
            errors.append([i, tag, kind, op[0]])
    if seen != set(truth):
        raise ValueError("Lost reference")
    return errors


def simultaneous(p, ref, predicted):
    if len(ref) != len(predicted) or {pair(*o[1:3]) for o in ref} != {
        pair(*o[1:3]) for o in predicted
    }:
        raise ValueError("Changed addresses")
    ops = [*ref, *predicted]
    sol = optimize(p, ops, turn=True, hard=True)
    if sol is None:
        return {"fits": 0, "solution": None}
    q = restore(p, sol)
    err = max(residual(q, op) for op in ops)
    shift = displacement(p, q)
    if shift > sol["radius"] + 1e-5 or err > 3.00001:
        raise ValueError("Invalid joint witness")
    return {
        "fits": int(sol["radius"] <= 10.000001),
        "solution": sol,
        "peak_mm": shift,
        "worst_mm": err,
    }


def assess(g, d, b, ref):
    obj = d["drawing"]["geometry"]
    topo = compare(structure(obj), structure(json.loads(ref["geometry_text"])))
    if any(topo[k] != v for k, v in b["base"]["latent"].items() if k in topo):
        raise ValueError("Topology changed")
    scores = g["scores"]
    complete = scores["raw"]["complete"]
    if complete > topo["incidence"]:
        raise ValueError("Non-isomorphic complete match")
    proof = g["proof"]["initial"]
    ref_ops = proof["ops"]
    cache = {}
    evidence = {}
    bound = {}
    if complete:
        p = parse_output(compact(obj), "geometry")[0]
        truth = expected(*reference(ref))
        bound, evidence["reference"] = reference_bound(p, ref_ops)
    out = {}
    for method in METHODS:
        s = scores[method]
        rejected = s["generation_rejected"] + s["relation_rejected"]
        if (
            rejected + s["solver_failed"] + s["valid"] != 1
            or s["complete"] != complete * s["valid"]
        ):
            raise ValueError("Changed accounting")
        full = s["full_rule"]
        own = full * s["self_pass"]
        if full > s["complete"] or own * s["verified"] != s["joint"]:
            raise ValueError("Inconsistent stages")
        row = {
            "rejected": rejected,
            "solver": s["solver_failed"],
            "matched": s["complete"],
            "full": full,
            "executed": own,
            "joint": s["joint"],
            "fits": 0,
            "errors": [],
        }
        if complete and s["valid"]:
            codes = d["rules"]["equal" if method == "raw" else method]
            ops = expand(obj, codes)
            errors = differences(obj["stitches"], proof["correspondence"], ops, truth)
            if int(not errors) != full or len(errors) + s["hits"] != len(ref_ops):
                raise ValueError("Changed instruction grade")
            row["errors"] = errors
            if full:
                key = compact(codes)
                if key not in cache:
                    evidence[method] = simultaneous(p, ref_ops, ops)
                    cache[key] = method
                    a, both = (
                        evidence["reference"]["solution"],
                        evidence[method]["solution"],
                    )
                    if both is not None and (
                        a is None or both["radius"] < a["radius"] - 1e-5
                    ):
                        raise ValueError("Relaxation more expensive")
                row["witness"] = cache[key]
                row["fits"] = evidence[cache[key]]["fits"]
                if not s["joint"] <= row["fits"] <= bound["feasible"]:
                    raise ValueError("Invalid joint bound")
        out[method] = row
    return {
        "group": group(topo),
        "oriented": topo["oriented"],
        "complete": complete,
        "bound": bound,
        "proof": evidence,
        "results": out,
    }


def split(r, method):
    z = r["results"][method]
    if not r["complete"]:
        return "incomplete"
    if not r["bound"]["feasible"]:
        return "blocked"
    if not z["full"]:
        return "incorrect"
    if not z["fits"]:
        return "conflict"
    if not z["joint"]:
        return "remaining"
    return "success"


def tables(rows):
    funnel, pairs, kinds, limits = [], [], [], []
    for tag in ("all", *GROUPS, "signed_only", "graph_unordered", "novel"):
        g = [
            r
            for r in rows
            if tag == "all"
            or r["group"] == tag
            or (tag == "novel" and r["novel"])
            or (
                r["group"] == "graph_only"
                and tag == ("signed_only" if r["oriented"] else "graph_unordered")
            )
        ]
        general = {"group": tag, "n": len(g), "complete": sum(r["complete"] for r in g)}
        limits.append(
            dict(
                **general,
                **{
                    k: sum(r["bound"].get(k, 0) for r in g)
                    for k in (
                        "endpoint",
                        "direction",
                        "coupled",
                        "feasible",
                        "blocked_plain",
                        "blocked_ease",
                        "blocked_gather",
                    )
                },
            )
        )
        for m in METHODS:
            stages = Counter(split(r, m) for r in g)
            values = {
                k: sum(r["results"][m][k] for r in g)
                for k in (
                    "rejected",
                    "solver",
                    "matched",
                    "full",
                    "executed",
                    "joint",
                    "fits",
                )
            }
            if (
                stages["success"] != values["joint"]
                or stages["remaining"] + values["joint"] != values["fits"]
            ):
                raise ValueError("Incorrect partition")
            funnel.append(
                dict(
                    **general,
                    method=m,
                    **values,
                    **{
                        k: stages[k]
                        for k in ("blocked", "incorrect", "conflict", "remaining")
                    },
                )
            )
            if m in CONTROLS:
                paired = [(r["results"]["program"], r["results"][m]) for r in g]
                pairs.append(
                    dict(
                        **general,
                        control=m,
                        **{
                            k + "_" + label: sum(
                                (a[k] - b[k]) == direction for a, b in paired
                            )
                            for k in ("full", "fits", "joint")
                            for label, direction in (("gain", 1), ("loss", -1))
                        },
                    )
                )
            if tag != "all":
                continue
            bad = [r for r in g if split(r, m) == "incorrect"]
            by_error = Counter(
                t for r in bad for _, t, _, _ in r["results"][m]["errors"]
            )
            kinds.append(
                dict(
                    method=m,
                    n=len(bad),
                    missing=sum(not r["results"][m]["errors"] for r in bad),
                    one=sum(len(r["results"][m]["errors"]) == 1 for r in bad),
                    multiple=sum(len(r["results"][m]["errors"]) > 1 for r in bad),
                    **{k + "_seams": by_error[k] for k in ERRORS},
                    **{
                        k + "_designs": sum(
                            any(e[1] == k for e in r["results"][m]["errors"])
                            for r in bad
                        )
                        for k in ERRORS
                    },
                    **{
                        "full_" + c: sum(r["results"][c]["full"] for r in bad)
                        for c in METHODS
                    },
                )
            )
    return {
        "capacity_funnel.csv": funnel,
        "capacity_pairs.csv": pairs,
        "capacity_limits.csv": limits,
        "capacity_errors.csv": kinds,
    }


def run(root, paired, refs, first, published):
    private(root)
    out = root / "role_capacity"
    src = {k: inputs(root / k, "all", v) for k, v in SOURCES.items()}
    seals = {k: digest(root / k / "all/done.json") for k in src}
    m = src["role_execution"][0]
    if not (
        seals["role_execution"] == EXEC
        and seals["boundary_role_pool_grade"] == m["control"] == BASE
        and seals["role_outlines"] == m["draw"]
        and digest(refs) == m["refs"]
        and digest(paired / "paired.json") == src["role_outlines"][0]["paired"]
    ):
        raise ValueError("Changed source")
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "spec": digest(SPEC),
        "inputs": seals,
        "helpers": {
            **m["helpers"],
            **signature(
                (
                    *SOURCES.values(),
                    "neutral_radius",
                    "minimum_seam_radius",
                    "free_boundary_lengths",
                    "score_prefix_beam",
                    "score_rule_recovery",
                    "shared_lengths",
                    "score_coupled_images",
                    "score_stitch_program",
                    "audit_sewn_order",
                )
            ),
        },
    }
    if published:
        old, saved = inputs(out, "all", Path(__file__).stem)
        if old != meta:
            raise ValueError("Changed protocol")
    else:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", meta)
        saved = {}
    pilot = None if first else inputs(out, "first", Path(__file__).stem)[1]
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        sig = {k: v[1][name] for k, v in src.items()}
        g, d, b = [checked(root / k, v[1], i) for k, v in src.items()]
        if (
            g["input"] != [sig["role_outlines"], sig["boundary_role_pool_grade"]]
            or g["novel"] != b["novel"]
        ):
            raise ValueError("Mismatched cases")
        row = json.loads(
            compact(
                dict(
                    rank=i,
                    source=digest(out / "protocol.json"),
                    input=sig,
                    novel=g["novel"],
                    **assess(g, d, b, truth[i - 1]),
                )
            )
        )
        if (published and checked(out, saved, i) != row) or (
            pilot and i in PILOT and checked(out, pilot, i) != row
        ):
            raise ValueError("Changed witness")
        if not published:
            record_json(out / name, row)
            saved[name] = digest(out / name)
        rows.append({k: v for k, v in row.items() if k != "proof"})
    data = {} if first else tables(rows)
    part = "first" if first else "all"
    if not published:
        finish(out, part, saved, data)
    for k, v in data.items():
        if (
            published
            and not render(v)
            == (Path("reports") / k).read_bytes()
            == (out / part / k).read_bytes()
        ):
            raise ValueError("Different report")
        print(k, digest(out / part / k))
        print(render([r for r in v if r.get("group", "all") == "all"]).decode())
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
