"""Design-level coverage on sealed lists. The reference never selects a deployable program."""

import argparse
import json
from pathlib import Path

from audit_allocation_capacity import evaluate
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_stitch_vertex import as_trace
from guard_cut_geometry import failures
from local_request_conflict import local_fit
from minimum_seam_radius import individual
from predict_stitch_program import digest, record_json
from run_free_boundary import assess, grade, mapping_of
from score_coupled_images import cohort
from score_live_address import cohorts
from score_stitch_program import parse_output
from seam_fragments import signature

from sewable.gen.stitch_program import compact, expand


def blocked(p, truth, ops):
    lookup = {pair(*o[1:3]): o for o in truth}
    out = []
    for i, y in enumerate(ops):
        key = pair(*y[1:3])
        x = lookup[key]
        if x[0] == y[0] == "seam_equal":
            continue
        box = [individual(p.edge(a), 10.0)[1] for a in key]
        if not local_fit(key, box, [x, y]):
            out.append(i)
    return out


def measure(ref, b, s, d, g, a, c, r):
    prior = a["counts"]["receiver"]
    base = g["scores"]["receiver"]
    path = s["paths"]["plain"]
    e = {"orthogonal": path["entries"][path["owners"]["separate"]], **d["entries"]}[
        d["owners"]["receiver"]
    ]
    if r["entries"]["0"] != {"codes": e["rules"], "solution": e["solution"]}:
        raise ValueError("Changed first choice")
    truth = b["proof"]["free"]["initial"]
    truth = truth["ops"] if truth else []
    conflict = c["counts"]["conflicting"]
    scores = {}
    ctx = None
    if len(r["entries"]) > 1:
        obj = e["drawing"]["geometry"]
        p = parse_output(compact(obj), "geometry")[0]
        issues = failures(p)
        tr = as_trace(g["proof"][d["owners"]["receiver"]]["initial"])
    for k, item in r["entries"].items():
        if k == "0":
            z = prior
            ok = base["verified"]
            missing = sorted(x for x, _ in c["proof"].get("witnesses", []))
            detail = None
        else:
            sol = item["solution"]
            ops = sorted(expand(obj, item["codes"]), key=lambda o: pair(*o[1:3]))
            z, detail = evaluate(p, sol, truth, ops, prior["complete"])
            if any(
                z[col] != prior[col]
                for col in ("roles", "possible", "matched", "eligible", "nonmodal")
            ):
                raise ValueError("Changed eligibility")
            missing = blocked(p, truth, ops) if conflict else []
            if missing and z["joint_possible"]:
                raise ValueError("Local inconsistency")
            stats, q = assess(p, sol, tr, base, issues)
            ok = 0
            if stats["cut_directed"]:
                if ctx is None:
                    ctx = mapping_of(p, ref, tr)
                result, audit = grade(q, ctx, tr, stats)
                detail["audit"] = audit
                ok = result["verified"]
        scores[k] = {
            "verified": ok,
            "blocked": missing,
            "detail": detail,
            **{
                j: z[j]
                for j in (
                    "joint_possible",
                    "own_possible",
                    "both_pass",
                    "hits",
                    "both",
                    "over",
                    "own_bad",
                )
            },
        }
    return {
        "scores": scores,
        "plans": r["plans"],
        "conflict": conflict,
        "amount_only": c["counts"]["amount_only"],
        "eligible": prior["eligible"],
        "merged": int(len(r["parts"]) < len(r["active"])),
    }


def coverage(r, m, k):
    ids = r["plans"][m][:k]
    if not ids or ids[0] != "0" or len(set(ids)) != len(ids):
        raise ValueError("Bad candidate list")
    seq = [r["scores"][i] for i in ids]
    out = {
        j: max(x[j] for x in seq)
        for j in ("verified", "joint_possible", "both_pass", "hits", "both")
    }
    conflict = r["conflict"]
    missing = [set(x["blocked"]) for x in seq]
    out.update(
        eligible=r["eligible"],
        conflicting=conflict,
        amount_only=r["amount_only"],
        merged=r["merged"],
        alternatives=len(ids) - 1,
        changed=int(ids != r["plans"]["independent"][:k]),
        failures=sum(x["own_bad"] > 0 for x in seq[1:]),
        min_over=min(x["over"] for x in seq),
        resolved=conflict * out["joint_possible"],
        executed=conflict * out["both_pass"],
        verified_conflict=conflict * out["verified"],
        uncovered=len(set.intersection(*missing)),
        min_local=min(map(len, missing)),
        compatible=conflict * int(any(not v for v in missing)),
        recombine_bound=conflict * int(not set.intersection(*missing)),
        slot_verified=seq[-1]["verified"] if len(seq) == k else seq[0]["verified"],
        slot_joint=seq[-1]["joint_possible"]
        if len(seq) == k
        else seq[0]["joint_possible"],
    )
    return out


def report(rows, first):
    table = []
    for tag, group in [("pilot", rows)] if first else cohorts(rows):
        for k in (1, 2, 5):
            by = {
                m: [coverage(r, m, k) for r in group] for m in ("independent", "linked")
            }
            for m, seq in by.items():
                z = {
                    "support": tag,
                    "method": m,
                    "n": len(group),
                    "budget": k,
                    **{key: sum(v[key] for v in seq) for key in seq[0]},
                }
                other = by["linked" if m == "independent" else "independent"]
                for j in (
                    "verified",
                    "joint_possible",
                    "both_pass",
                    "hits",
                    "resolved",
                ):
                    z[j + "_wins"] = sum(
                        v[j] > u[j] for v, u in zip(seq, other, strict=True)
                    )
                table.append(z)
    return {"sets.csv": table}


def run(
    paired, refs, base, source, draw, grade_root, capacity, conflict, sets, out, first
):
    roots = (base, source, draw, grade_root, capacity, conflict, sets)
    names = (
        "grade_panel_vectors",
        "draw_signed_feed",
        "draw_allocations",
        "grade_allocations",
        "audit_allocation_capacity",
        "audit_joint_conflicts",
        "project_ratio_sets",
    )
    part = "first" if first else "all"
    meta, locks = zip(
        *(
            inputs(p, part if p == sets else "all", k)
            for p, k in zip(roots, names, strict=True)
        ),
        strict=True,
    )
    hashes = [
        digest(p / ("first" if p == sets and first else "all") / "done.json")
        for p in roots
    ]
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta[2]["paired"] != digest(paired / "paired.json")
        or meta[3]["refs"] != digest(refs)
        or [meta[3]["inputs"][j] for j in (2, 3, 0)]
        != [digest(p / "protocol.json") for p in roots[:3]]
        or meta[-1]["inputs"][1:] != hashes[1:3]
        or [meta[5]["inputs"][j] for j in (0, 2, 3, 4)]
        != [hashes[j] for j in (0, 1, 2, 4)]
    ):
        raise ValueError("Mixed inputs")
    if not first:
        _, pilot = inputs(sets, "first", names[-1])
        if len(pilot) != 8 or any(locks[-1][f] != v for f, v in pilot.items()):
            raise ValueError("Changed pilot")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **meta[3]["helpers"],
                **meta[5]["helpers"],
                **meta[6]["helpers"],
                **signature(
                    (
                        *names,
                        "run_free_boundary",
                        "guard_cut_geometry",
                        "grade_stitch_vertex",
                    )
                ),
            },
            "inputs": hashes[:-1] + [digest(sets / "protocol.json")],
            "refs": digest(refs),
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    rows = []
    for i, ref in enumerate(cohort(paired, refs)[: 8 if first else 500], 1):
        f = f"case_{i:03d}.json"
        b, s, d, g, a, c, r = [
            checked(p, h, i) for p, h in zip(roots, locks, strict=True)
        ]
        hh = [k[f] for k in locks]
        if (
            r["input"][1:] != hh[1:3]
            or [g["input"][j] for j in (2, 3, 0)] != hh[:3]
            or [c["input"][j] for j in (0, 2, 3, 4)] != [hh[j] for j in (0, 1, 2, 4)]
        ):
            raise ValueError("Unpaired")
        result = measure(ref, b, s, d, g, a, c, r)
        row = {
            "source": stamp,
            "rank": i,
            "input": hh,
            **{k: a[k] for k in ("unseen", "novel", "population")},
            **result,
        }
        record_json(out / f, json.loads(compact(row)))
        files[f] = digest(out / f)
        rows.append(row)
        if i % 50 == 0:
            print(i, flush=True)
    finish(out, part, files, report(rows, first))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "paired",
        "refs",
        "base",
        "source",
        "draw",
        "grade_root",
        "capacity",
        "conflict",
        "sets",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
