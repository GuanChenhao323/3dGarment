"""Test training values on independently verified coordinates, then execute from raw."""

import argparse
import json
from collections import Counter
from pathlib import Path

from audit_contour_support import obtainable, proposals
from check_plan_evidence import render
from check_role_gains import LOCK as CROSS
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from fit_contour_amounts import addresses, groups, load_fit
from grade_continued_roles import SYMMETRIC
from grade_masked_seams import LOCK
from grade_stitch_addresses import assess
from paired_controls import references
from paired_program_peers import DEVELOPMENT, archive, solve
from predict_stitch_program import digest
from project_contour_amounts import FIT
from project_geometry_amounts import tighten
from project_stitch_addresses import ARMS, answers
from reserve_receiver_error import impose
from score_rule_recovery import expected
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from trace_paired_policy_disagreement import LOOK, study
from train_masked_seams import SPEC

from sewable.check.seamline import seam_line_residual
from sewable.gen.stitch_program import compact

LIMIT = "cc50d985973475238a7d7b0981a22a05fa2031fd4611c50133f7d51fde4eaaa8"
PLAN = Path("docs/number-witness.md")
MENUS = ("four", "pool")


def pick(values, start, req, d, r):
    good = [float(v) for v in values if obtainable(float(v), req)]
    both = [v for v in good if seam_line_residual(req[0], d, r, v) <= 3]
    return bool(good), min(both, key=lambda v: (abs(v - start), v), default=None)


def evaluate(text, arm, item, old, v, ref, bank):
    if not v or v["roles"]["joint"] or not v["all"]["joint"]:
        return None
    obj = json.loads(text)
    obj.pop("relations", None)
    p = parse_output(compact(obj), "geometry")[0]
    witness = v["operations"]["procedure"]
    q = impose(p, witness["vertices"])
    est = v["operations"]["length"]["operations"]
    truth = expected(*ref)
    sites = {}
    for (a, b, _), spec, link in zip(
        obj["stitches"], addresses(obj), v["proof"]["initial"], strict=True
    ):
        u, w = link["gt"]
        req = truth.pop(pair(u, w))
        sites[pair(a, b)] = (a, spec, req)
    if truth:
        raise ValueError("Missing request")
    flags = []
    menus = {k: [] for k in MENUS}
    for op, exact in zip(est, witness["operations"], strict=True):
        kind, a, b = op[:3]
        start, spec, req = sites.pop(pair(a, b))
        if kind == "seam_equal":
            for m in menus.values():
                m.append(op)
            continue
        d, r = [q.edge(tuple(t)).length() for t in (a, b)]
        if (
            req[0] != kind
            or req[2] != exact[3]
            or seam_line_residual(kind, d, r, exact[3]) > 3
        ):
            raise ValueError("Changed oracle")
        hit, chosen = pick([op[3]], op[3], req, d, r)
        if chosen is not None:
            for m in menus.values():
                m.append(op)
            continue
        side = int(tuple(start) != tuple(a))
        raw = [p.edge(tuple(t)).length() for t in (a, b)]
        _, (_, top) = bank.select(spec, kind, side, *raw)
        key = next(g for g in groups(spec, kind, side) if g in bank.groups)
        pool = bank.cache[key]
        four = proposals(pool, *raw, True)[:4]
        if top != op[3] or four[0] != top:
            raise ValueError("Estimate drift")
        record = {"kind": kind, "op": op, "miss": int(not hit)}
        for k, vals in zip(MENUS, (four, pool.values), strict=True):
            ok, best = pick(vals, top, req, d, r)
            record[k] = [ok, best]
            if best is not None:
                menus[k].append([kind, a, b, best])
        flags.append(record)
    if sites:
        raise ValueError("Missing site")
    results = {"procedure": witness}
    memo = {compact(witness["operations"]): witness}
    assignment = {}
    for k, ops in menus.items():
        if len(ops) != len(est):
            continue
        key = compact(ops)
        if key not in memo:
            before = solve(p, ops)
            up, _ = tighten(p, before)
            memo[key] = up or before
        if ops == est and memo[key] != v["operations"]["length"]:
            raise ValueError("Different solve")
        assignment[k] = memo[key]
    outcomes = {}
    for k in MENUS:
        variants = {
            "equal": item["variants"]["equal"],
            "length": assignment.get(k, v["operations"]["length"]),
            **results,
        }
        z, records = assess(
            compact(obj),
            "geometry",
            {"coverage": item["coverage"], "variants": variants},
            ref,
        )
        if (
            z["procedure"] != v["all"]
            or z["equal"] != old["results"][arm + "_equal"]
            or records["initial"] != v["proof"]["initial"]
        ):
            raise ValueError("Wrong witness")
        if k in assignment:
            if not z["length"]["full_rule"]:
                raise ValueError("Inconsistent amount recovery")
            outcomes[k] = z["length"]
        elif z["length"] != v["roles"]:
            raise ValueError("Changed reference")
    c = v["controls"]["model"]
    return {
        "selected": assignment,
        "scores": outcomes,
        "changed": flags,
        "model": c["side"] == c["matched"],
    }


def tables(rows):
    table = []
    for arm in ARMS:
        for group in ("all", "model"):
            g = [r[arm] for r in rows if r[arm] and (group == "all" or r[arm]["model"])]
            hits = [s for t in g for s in t["changed"]]
            kinds = [{x["kind"] for x in t["changed"]} for t in g]
            counter = Counter((v["kind"], v["miss"]) for v in hits)
            for k in MENUS:
                table.append(
                    {
                        "drawing": arm,
                        "subset": group,
                        "menu": k,
                        "n": len(rows),
                        "eligible": len(g),
                        "unchanged": kinds.count(set()),
                        "gather_only": kinds.count({"gather"}),
                        "ease_only": kinds.count({"ease"}),
                        "mixed": kinds.count({"ease", "gather"}),
                        "multiple": sum(len(v["changed"]) > 1 for v in g),
                        "gather_miss": counter["gather", 1],
                        "gather_witness": counter["gather", 0],
                        "ease_miss": counter["ease", 1],
                        "ease_witness": counter["ease", 0],
                        "instruction": sum(
                            all(x[k][0] for x in t["changed"]) for t in g
                        ),
                        "supported": sum(k in t["scores"] for t in g),
                        "joint": sum(
                            t["scores"][k]["joint"] for t in g if k in t["scores"]
                        ),
                    }
                )
    return {"number_witness.csv": table}


def run(val, refs, draw, look, root, first, published):
    cases, texts, seal = answers(val.parent / "paired", val, False)
    cohort, prior, df, lf = study(val, refs, draw, look)
    sym = root / "symmetric"
    cross = root / "continued_cross"
    src = root / "masked_seam_draw"
    p, pf = inputs(src, "all", "project_masked_seams")
    m, ms = inputs(sym, "all", "grade_symmetric_execution")
    c, cs = inputs(cross, "all", "grade_continued_roles")
    if not (
        cases == cohort
        and seal == DEVELOPMENT
        and texts["program"] == prior
        and digest(src / "all/done.json") == LOCK
        and digest(sym / "all/done.json") == SYMMETRIC == c["sources"][0]
        and digest(cross / "all/done.json") == CROSS
        and digest(root / "fit/all/done.json") == FIT
        and p["plan"] == digest(SPEC)
        and m["refs"] == digest(refs)
    ):
        raise ValueError("Drift")
    base = root / "fixed_reader_limit"
    _, ix = inputs(base, "all", "fixed_reader_limit")
    if digest(base / "all/done.json") != LIMIT:
        raise ValueError("Wrong oracle records")
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "sources": [LOCK, LOOK, CROSS, SYMMETRIC, LIMIT],
        "spec": digest(PLAN),
        "amounts": FIT,
        "refs": digest(refs),
        "helpers": {
            **p["helpers"],
            **m["helpers"],
            **signature(
                (
                    "project_masked_seams",
                    "seam_reach",
                    "fixed_reader_limit",
                    "audit_contour_support",
                    "reserve_receiver_error",
                    "grade_masked_seams",
                    "fit_contour_amounts",
                    "grade_continued_roles",
                    "grade_symmetric_execution",
                    "grade_stitch_addresses",
                    "program_peer_tables",
                )
            ),
        },
    }
    out = root / "number_witness"
    if published:
        meta, idx = inputs(out, "all", Path(__file__).stem)
        rows = [checked(out, idx, i) for i in range(1, 501)]
        if stamp != meta or any(
            r["input"] != [f[f"case_{i:03d}.json"] for f in (df, lf, pf, cs, ix)]
            for i, r in enumerate(rows, 1)
        ):
            raise ValueError("Changed grades")
    else:
        bank = load_fit(root)
        targets = references(cases[:8] if first else cases, "val", refs)

        def one(i, name):
            d = checked(draw, df, i)
            old = checked(look, lf, i)
            pred = checked(src, pf, i)
            prev = checked(cross, cs, i)
            if not (
                d["design"] == cases[i - 1]["design_id"]
                and old["input"] == pred["input"][0] == df[name]
                and prev["input"][0] == ms[name]
                and checked(sym, ms, i)["input"][:2] == [df[name], lf[name]]
            ):
                raise ValueError("Unpaired input")
            ref = reference(targets[cases[i - 1]["garment_id"]])
            b = checked(base, ix, i)
            if b["input"] != [f[name] for f in (df, lf, pf, cs)]:
                raise ValueError("Parent changed")
            result = {
                "input": [f[name] for f in (df, lf, pf, cs, ix)],
                "unseen": prev["unseen"],
            }
            for arm in ARMS:
                result[arm] = evaluate(
                    texts[arm][i - 1],
                    arm,
                    d["drawings"][arm],
                    old,
                    b[arm],
                    ref,
                    bank,
                )
            return result

        rows = archive(out, stamp, first, one, tables)
    if not first:
        t = tables(rows)
        for k, z in t.items():
            path = out / "all" / k
            if (
                render(z) != path.read_bytes()
                or published
                and (Path("reports") / k).read_bytes() != path.read_bytes()
            ):
                raise ValueError("Different aggregate")
            print(k, digest(path))
    print(digest(out / ("first" if first else "all") / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "refs", "draw", "look", "root"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        g.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
