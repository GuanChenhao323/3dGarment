"""Compare training numbers on one fixed set of verified witnesses."""

import argparse
import json
from collections import Counter
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from fit_contour_amounts import addresses, groups, load_fit
from grade_stitch_addresses import assess
from number_witness import LIMIT, pick
from paired_controls import references
from paired_program_peers import DEVELOPMENT, archive, solve
from predict_stitch_program import digest
from project_geometry_amounts import tighten
from project_stitch_addresses import ARMS, answers
from reserve_receiver_error import impose
from score_rule_recovery import expected
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from trace_paired_policy_disagreement import study

from sewable.gen.stitch_program import compact

SOURCE = "b784474ddd222d49e78a054b4bbf6ee1783c91c92f86c51c08e778eec684a448"
PLAN = Path("docs/number-replay.md")
POLICIES = ("retain", "replace", "reset")


def status(z):
    if z["joint"]:
        return "joint"
    if not z["own"]:
        return "own"
    if z["over"]:
        return "residual"
    if not z["t2"]:
        return "t2"
    if z["t1_fail"]:
        return "cut"
    return "rematch"


def evaluate(text, arm, item, old, v, w, ref, bank):
    if not w or "pool" not in w["selected"]:
        return None
    obj = json.loads(text)
    obj.pop("relations", None)
    p = parse_output(compact(obj), "geometry")[0]
    witness = v["operations"]["procedure"]
    q = impose(p, witness["vertices"])
    truth = expected(*ref)
    sites = {}
    for (a, b, _), spec, link in zip(
        obj["stitches"], addresses(obj), v["proof"]["initial"], strict=True
    ):
        sites[pair(a, b)] = (a, spec, truth.pop(pair(*link["gt"])))
    options = {k: [] for k in POLICIES}
    errors = {k: [] for k in POLICIES}
    for op in v["operations"]["length"]["operations"]:
        kind, a, b = op[:3]
        start, spec, req = sites.pop(pair(a, b))
        if kind == "seam_equal":
            for z in options.values():
                z.append(op)
            continue
        d, r = [q.edge(tuple(t)).length() for t in (a, b)]
        g = next(
            g
            for g in groups(spec, kind, int(tuple(start) != tuple(a)))
            if g in bank.groups
        )
        values = sorted({t for t, _, _ in bank.groups[g]})
        _, near = pick(values, op[3], req, d, r)
        _, center = pick(values, req[2], req, d, r)
        if near is None or center is None:
            raise ValueError("Support drift")
        for k, val in zip(
            POLICIES, (near, near if near == op[3] else center, center), strict=True
        ):
            options[k].append([kind, a, b, val])
            errors[k].append(
                abs(val - req[2]) * req[3] / (req[2] + int(kind == "ease"))
            )
    if sites or truth:
        raise ValueError("Wrong support")
    memo = {}
    scores = {}
    for k, ops in options.items():
        key = compact(ops)
        if key not in memo:
            before = solve(p, ops)
            up, _ = tighten(p, before)
            sol = up or before
            variants = {
                "equal": item["variants"]["equal"],
                "length": sol,
                "procedure": witness,
            }
            z, records = assess(
                compact(obj),
                "geometry",
                {"coverage": item["coverage"], "variants": variants},
                ref,
            )
            if (
                z["procedure"] != v["all"]
                or not z["length"]["full_rule"]
                or z["equal"] != old["results"][arm + "_equal"]
                or records["initial"] != v["proof"]["initial"]
            ):
                raise ValueError("Witness mismatch")
            memo[key] = (sol, z["length"])
        sol, grade = memo[key]
        if k == "retain" and (
            sol != w["selected"]["pool"] or grade != w["scores"]["pool"]
        ):
            raise ValueError("Changed Retain")
        scores[k] = {
            "solution": sol,
            "result": status(grade),
            "score": grade,
            "max_mm": max(errors[k], default=0.0),
        }
    return {"model": w["model"], "scores": scores}


def tables(rows):
    result = []
    for arm in ARMS:
        for tag in ("all", "model"):
            subset = [
                r[arm]["scores"]
                for r in rows
                if r[arm] and (tag == "all" or r[arm]["model"])
            ]
            for k, base in zip(POLICIES, ("retain", "retain", "replace"), strict=True):

                def delta(g, base=base, k=k):
                    return g[k]["score"]["joint"] - g[base]["score"]["joint"]

                counts = Counter(g[k]["result"] for g in subset)
                result.append(
                    {
                        "drawing": arm,
                        "subset": tag,
                        "method": k,
                        "n": len(rows),
                        "supported": len(subset),
                        "changed": sum(
                            g[k]["solution"]["operations"]
                            != g[base]["solution"]["operations"]
                            for g in subset
                        ),
                        "over_two": sum(g[k]["max_mm"] > 2 for g in subset),
                        **{
                            f: counts[f]
                            for f in (
                                "own",
                                "residual",
                                "t2",
                                "cut",
                                "rematch",
                                "joint",
                            )
                        },
                        "gain": sum(delta(g) > 0 for g in subset),
                        "loss": sum(delta(g) < 0 for g in subset),
                        "recovered": sum(delta(g, "retain") > 0 for g in subset),
                    }
                )
    return {"number_replay.csv": result}


def run(val, refs, draw, look, root, first, published):
    cases, texts, seal = answers(val.parent / "paired", val, False)
    cohort, prior, df, lf = study(val, refs, draw, look)
    base = root / "fixed_reader_limit"
    src = root / "number_witness"
    _, ix = inputs(base, "all", "fixed_reader_limit")
    m, wi = inputs(src, "all", "number_witness")
    if not (
        cases == cohort
        and seal == DEVELOPMENT
        and texts["program"] == prior
        and m["refs"] == digest(refs)
        and digest(src / "all/done.json") == SOURCE
        and digest(base / "all/done.json") == LIMIT
        and digest(root / "fit/all/done.json") == m["amounts"]
    ):
        raise ValueError("Parents changed")
    out = root / "number_replay"
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "sources": [SOURCE, LIMIT],
        "spec": digest(PLAN),
        "helpers": {**m["helpers"], **signature(("number_witness",))},
    }
    if published:
        meta, idx = inputs(out, "all", Path(__file__).stem)
        rows = [checked(out, idx, i) for i in range(1, 501)]
        if stamp != meta or any(
            r["input"] != wi[f"case_{i:03d}.json"] for i, r in enumerate(rows, 1)
        ):
            raise ValueError("Changed grades")
    else:
        bank = load_fit(root)
        targets = references(cases[:8] if first else cases, "val", refs)

        def one(i, name):
            d = checked(draw, df, i)
            old = checked(look, lf, i)
            b = checked(base, ix, i)
            w = checked(src, wi, i)
            if (
                w["input"] != [*b["input"], ix[name]]
                or b["input"][:2] != [df[name], lf[name]]
                or d["design"] != cases[i - 1]["design_id"]
            ):
                raise ValueError("Wrong record")
            ref = reference(targets[cases[i - 1]["garment_id"]])
            return {
                "input": wi[name],
                **{
                    arm: evaluate(
                        texts[arm][i - 1],
                        arm,
                        d["drawings"][arm],
                        old,
                        b[arm],
                        w[arm],
                        ref,
                        bank,
                    )
                    for arm in ARMS
                },
            }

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
