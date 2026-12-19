"""Reference interventions and joint upper bounds on frozen 8B development drawings."""

import argparse
import json
from collections import Counter
from pathlib import Path

from check_plan_evidence import render
from check_role_gains import LOCK as CROSS
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from fit_contour_amounts import load_fit
from grade_continued_roles import SYMMETRIC
from grade_masked_seams import LOCK
from grade_stitch_addresses import assess
from grade_symmetric_execution import small
from paired_controls import references
from paired_program_peers import DEVELOPMENT, archive, solve
from predict_stitch_program import digest
from project_contour_amounts import FIT
from project_geometry_amounts import tighten
from project_masked_seams import attach
from project_stitch_addresses import ARMS, answers
from score_rule_recovery import expected
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from seam_reach import bound, length_interval, locked, vertices
from trace_paired_policy_disagreement import LOOK, study
from train_masked_seams import SPEC

from sewable.gen.stitch_program import compact, expand

PLAN = Path("docs/fixed-reader-limit.md")


def slopes(op):
    if op[0] == "seam_equal":
        return (1.0, 1.0)
    if op[0] == "ease":
        return (1 / (1 + op[3]), 1.0)
    if op[0] == "gather":
        return (1 / op[3],) * 2
    raise ValueError("Unknown operation")


def common(x, y, ops, h=3.00001):
    a, A = x
    b, B = y
    L = max(slopes(v)[0] for v in ops)
    U = min(slopes(v)[1] for v in ops)
    return max(a, (b - h) / U) <= min(
        A, (B + h) / L, 2 * h / (L - U) if L > U else float("inf")
    )


def support(p, exact, est):
    pins = locked(p)
    flags = []
    for u, v in zip(exact, est, strict=True):
        if u[:3] != v[:3]:
            raise ValueError("Role changed")
        x, y = [
            length_interval(
                p.edge(tuple(k)), *(0.0 if z in pins else 10.0 for z in vertices(p, k))
            )
            for k in u[1:3]
        ]
        flags.append([common(x, y, ops) for ops in ([u], [v], [u, v])])
        if abs(bound(p, u, pins) - 3.00001) > 1e-7 and flags[-1][0] != (
            bound(p, u, pins) <= 3.00001
        ):
            raise ValueError("Inconsistent reference interval")
    return [int(all(col)) for col in zip(*flags, strict=True)]


def programs(obj, ref, links, p, bank):
    truth = expected(*ref)
    classes = []
    codes = []
    for i, ((a, b, _), link) in enumerate(zip(obj["stitches"], links, strict=True)):
        if link["stitch"] != i or link["source"] != "gt_match":
            raise ValueError("Not a complete mapping")
        u, v = link["gt"]
        kind, donor, val, _ = truth.pop(pair(u, v))
        side = int(tuple(u) != donor)
        if kind != link["type"] or (tuple(u), tuple(v))[side] != donor:
            raise ValueError("Role transfer error")
        codes.append(0 if kind == "seam_equal" else [kind, side, val])
        classes.append(
            0 if kind == "seam_equal" else (1 if kind == "ease" else 3) + side
        )
    if truth or not codes:
        raise ValueError("Missing stitch")
    exact = sorted(expand(obj, codes), key=lambda op: pair(*op[1:3]))
    est = attach(obj, classes, p, bank)
    return exact, est


def evaluate(text, arm, item, old, prior, ref, bank):
    keys = ("G", "C") if arm == "geometry" else ("P", "E")
    controls = {k: prior[v] for k, v in zip(("lookup", "model"), keys, strict=True)}
    if not old["results"][arm + "_equal"]["complete"]:
        if any(c["joint"] or c["complete"] for c in controls.values()):
            raise ValueError("Changed support")
        return None
    obj = json.loads(text)
    obj.pop("relations", None)
    p = parse_output(compact(obj), "geometry")[0]
    links = old["proof"][arm]["initial"]
    exact, est = programs(obj, ref, links, p, bank)
    feasible = support(p, exact, est)
    variants = {"equal": item["variants"]["equal"]}
    notes = {}
    for slot, ops in (("length", est), ("procedure", exact)):
        if slot == "procedure" and exact == est:
            variants[slot] = variants["length"]
            notes[slot] = "same"
            continue
        start = solve(p, ops)
        up, notes[slot] = tighten(p, start)
        variants[slot] = up or start
    z, records = assess(
        compact(obj),
        "geometry",
        {"coverage": item["coverage"], "variants": variants},
        ref,
    )
    if records["initial"] != links or z["equal"] != old["results"][arm + "_equal"]:
        raise ValueError("Grading drift")
    r = z["length"]
    t = z["procedure"]
    if not (
        r["complete"]
        and r["side"] == len(links)
        and t["full_rule"]
        and r["joint"] <= feasible[2]
        and t["joint"] <= feasible[0]
    ):
        raise ValueError("Invalid ceiling")
    for c in controls.values():
        if c["side"] == len(links) and small(r) != c:
            raise ValueError("Different role-perfect outcome")
        if c["joint"] > r["joint"]:
            raise ValueError("Joint ceiling violated")
    return {
        "controls": controls,
        "roles": r,
        "all": t,
        "bounds": feasible,
        "operations": variants,
        "proof": records,
        "notes": notes,
    }


def failure(v):
    if v["joint"]:
        return "joint"
    for key, name in (("full_rule", "instruction"), ("own", "execution"), ("t2", "t2")):
        if not v[key]:
            return name
    if v["over"]:
        return "reference"
    if v["t1_fail"]:
        return "cut"
    return "rematch"


def tables(rows):
    overall = []
    opportunity = []
    for arm in ARMS:
        g = [r[arm] for r in rows if r[arm]]
        base = {"drawing": arm, "n": len(rows), "complete": len(g)}
        for k, i in (("roles", 2), ("all", 0)):
            f = Counter(failure(r[k]) for r in g if r["bounds"][i])
            overall.append(
                {
                    **base,
                    "given": k,
                    "reference_possible": sum(r["bounds"][0] for r in g),
                    "estimate_possible": sum(r["bounds"][1] for r in g),
                    "both_possible": sum(r["bounds"][2] for r in g),
                    "full_rule": sum(r[k]["full_rule"] for r in g),
                    "verified": sum(r[k]["verified"] for r in g),
                    "blocked": sum(1 - r["bounds"][i] for r in g),
                    **{
                        x: f[x]
                        for x in (
                            "instruction",
                            "execution",
                            "t2",
                            "reference",
                            "cut",
                            "rematch",
                            "joint",
                        )
                    },
                }
            )
        for k in ("lookup", "model"):
            control = [r["controls"][k] for r in g]
            side = [int(c["side"] == c["matched"]) for c in control]
            for name, values in (
                ("roles", [r["roles"]["joint"] for r in g]),
                (
                    "numbers",
                    [s * r["all"]["joint"] for s, r in zip(side, g, strict=True)],
                ),
                ("all", [r["all"]["joint"] for r in g]),
            ):
                d = [v - c["joint"] for v, c in zip(values, control, strict=True)]
                opportunity.append(
                    {
                        **base,
                        "control": k,
                        "given": name,
                        "role_perfect": sum(side),
                        "baseline": sum(c["joint"] for c in control),
                        "joint": sum(values),
                        "gain": d.count(1),
                        "loss": d.count(-1),
                    }
                )
        d = [r["all"]["joint"] - r["roles"]["joint"] for r in g]
        opportunity.append(
            {
                **base,
                "control": "roles",
                "given": "all",
                "role_perfect": len(g),
                "baseline": sum(r["roles"]["joint"] for r in g),
                "joint": sum(r["all"]["joint"] for r in g),
                "gain": d.count(1),
                "loss": d.count(-1),
            }
        )
    return {"fixed_reader_limits.csv": overall, "fixed_reader_changes.csv": opportunity}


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
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "sources": [LOCK, LOOK, CROSS, SYMMETRIC],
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
    out = root / "fixed_reader_limit"
    if published:
        meta, idx = inputs(out, "all", Path(__file__).stem)
        rows = [checked(out, idx, i) for i in range(1, 501)]
        if stamp != meta or any(
            r["input"] != [f[f"case_{i:03d}.json"] for f in (df, lf, pf, cs)]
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
            result = {
                "input": [f[name] for f in (df, lf, pf, cs)],
                "unseen": prev["unseen"],
            }
            for arm in ARMS:
                result[arm] = evaluate(
                    texts[arm][i - 1],
                    arm,
                    d["drawings"][arm],
                    old,
                    prev["scores"],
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
