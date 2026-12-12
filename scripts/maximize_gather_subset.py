"""Exact maximum cardinality for nonmodal residual gathers, conditional on unchanged passing seams."""

import argparse
from itertools import combinations
from pathlib import Path

from audit_gather_conflicts import merge, witness
from free_boundary_lengths import restore
from guard_cut_geometry import failures
from metric_policy_factorial import restrict
from predict_stitch_program import digest, read, record_json
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual
from substitute_gather_amount import substitute
from summarize_visual_mates import write

from sewable.gen.stitch_program import compact, expand


def maximum(ids, individual, full, check):
    if set(individual) != set(ids) or len(set(ids)) != len(ids) or not ids:
        raise ValueError("Missing singletons")
    feasible = [i for i in ids if individual[i]["inside"]]
    if full["inside"] and feasible != ids:
        raise ValueError("Nonmonotone feasibility")
    tried = 0
    for n in range(len(feasible), 0, -1):
        best = None
        for keep in combinations(feasible, n):
            if n == len(ids):
                result = full
            elif n == 1:
                result = individual[keep[0]]
            else:
                result = check(keep)
                tried += 1
            if result["inside"]:
                best = (list(keep), result["clean"])
                if result["clean"]:
                    break
        if best is not None:
            return {"keep": best[0], "clean": best[1], "tried": tried}
    return {"keep": [], "clean": 1, "tried": tried}


def solve(rows, d, r, base, old):
    items = [x for x in rows if x["kind"] == "other"]
    (target,) = [x for x in items if x["scope"] == "all"]
    single = {x["ids"][0]: x["both"] for x in items if x["scope"] == "single"}
    ids = target["ids"]
    if not d["rank"] == r["rank"] == base["rank"] == old["rank"] or ids != [
        i
        for i, (kind, stage, _, after, _) in enumerate(old["program"]["seams"])
        if kind == "other" and stage == "correct" and after
    ]:
        raise ValueError("Different cases")
    obj = d["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    q = restore(p, **old["paths"]["program"]["step"])
    refs = base["paths"]["trace"]["oracle"]
    ops, _ = substitute(expand(obj, restrict(r["program"])), refs)
    protected = [t for t in merge(ops, refs) if residual(q, t) <= 3]
    initial = failures(p)

    def check(keep):
        return witness(p, merge(protected, [refs[i] for i in keep]), initial)

    result = maximum(ids, single, target["both"], check)
    chosen = result["keep"]
    if chosen and not check(chosen)["inside"]:
        raise ValueError("Failed to reproduce witness")
    return dict(
        rank=d["rank"],
        n=len(ids),
        inside=sum(v["inside"] for v in single.values()),
        **result,
    )


def summary(cases):
    out = []
    for n in [0] + sorted({v["n"] for v in cases}):
        rows = [v for v in cases if not n or v["n"] == n]
        out.append(
            {
                "size": n,
                "designs": len(rows),
                "targets": sum(v["n"] for v in rows),
                "inside": sum(v["inside"] for v in rows),
                "maximum": sum(len(v["keep"]) for v in rows),
                "covered": sum(len(v["keep"]) * v["clean"] for v in rows),
                "complete": sum(len(v["keep"]) == v["n"] for v in rows),
                "partial": sum(0 < len(v["keep"]) < v["n"] for v in rows),
                "zero": sum(not v["keep"] for v in rows),
                "tried": sum(v["tried"] for v in rows),
            }
        )
    return out


def run(pred, rules, base, archive, modal, grade, amount, audit, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    a = read(audit / "protocol.json")
    proof = read(amount / "all/done.json")
    meta = read(amount / "protocol.json")
    old = read(archive / "solve/all/done.json")
    if (
        a["source"] != digest(amount / "all/done.json")
        or a["code"] != digest(Path(__file__).with_name("audit_gather_conflicts.py"))
        or a["helpers"] != signature(a["helpers"])
        or proof["source"] != digest(amount / "protocol.json")
        or meta["source"] != digest(grade / "solve/all/done.json")
        or meta["controls"] != digest(archive / "solve/all/done.json")
        or old["source"] != digest(archive / "protocol.json")
        or read(archive / "protocol.json")["baseline"] != digest(base / "protocol.json")
        or read(grade / "protocol.json")["stamps"][3] != digest(modal / "protocol.json")
        or read(modal / "protocol.json")["source"] != digest(rules / "sealed.json")
        or read(rules / "sealed.json")["rules"] != digest(rules / "rules.json")
        or read(rules / "sealed.json")["source"] != digest(pred / "sealed.json")
        or read(pred / "sealed.json")["files"]["draw.json"]
        != digest(pred / "draw.json")
    ):
        raise ValueError("Changed sources")
    ds, rs = read(pred / "draw.json"), read(rules / "rules.json")
    if not len(ds) == len(rs) == len(a["records"]) == 500:
        raise ValueError("Different cohort")
    cases = []
    for i, rows in enumerate(a["records"]):
        if not any(x["kind"] == "other" for x in rows):
            continue
        name = f"case_{i+1:03d}.json"
        x, y, z = amount / name, archive / "solve" / name, base / name
        if (
            proof["files"][name] != digest(x)
            or old["files"][name] != digest(y)
            or read(y)["source"][0] != digest(z)
            or read(x)["rank"] != i + 1
        ):
            raise ValueError("Broken inputs")
        cases.append(solve(rows, ds[i], rs[i], read(z), read(x)))
        if first and len(cases) == 4:
            break
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "source": digest(audit / "protocol.json"),
            "records": cases,
        },
    )
    table = summary(cases)
    write(out / "summary.csv", table)
    print("complete", len(cases), len(table), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "pred",
        "rules",
        "base",
        "archive",
        "modal",
        "grade",
        "amount",
        "audit",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
