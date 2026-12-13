"""Privileged ratio and role substitutions at frozen, generated seam addresses."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_design_pool import pick
from draw_port_stream import checked
from draw_spatial_ratio import context, realize
from free_boundary_lengths import restore
from grade_direct_control import aggregate
from grade_port_stream import FIELDS, RAW, RULES, evaluate
from grade_spatial_ratio import COMPARE
from grade_stitch_vertex import sealed
from predict_pair_readout import heads
from predict_receiver import solve
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_joint_runs import effect
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from solve_local_seam_graph import residual
from solve_shared_lengths import groups
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval
from train_pair_readout import backbone

from sewable.gen.stitch_program import compact

MODES = ("late", "solver", "amount", "roles")
PAIRS = (
    ("amount", "late"),
    ("solver", "late"),
    ("amount", "solver"),
    ("roles", "amount"),
    ("roles", "late"),
)


def replace(stitches, base, ops):
    index = {pair(*s[:2]): i for i, s in enumerate(stitches)}
    if len(index) != len(base) or len(index) != len(stitches):
        raise ValueError("Invalid addresses")
    amount = list(base)
    roles = list(base)
    counts = {
        "matched": len(ops),
        "gathers": 0,
        "eligible": 0,
        "reversed": 0,
        "missing": 0,
        "false": 0,
        "changed": 0,
    }
    seen = set()
    for t in ops:
        j = index[pair(*t[1:3])]
        if j in seen:
            raise ValueError("Duplicate operation")
        seen.add(j)
        p = base[j]
        if p and (p[0] != "gather" or p[1] not in (0, 1)):
            raise ValueError("Unexpected role")
        if t[0] in ("seam_equal", "ease"):
            roles[j] = 0
            counts["false"] += int(bool(p))
            continue
        if t[0] != "gather" or t[3] <= 1:
            raise ValueError("Invalid reference")
        counts["gathers"] += 1
        d = [tuple(x) for x in stitches[j][:2]].index(tuple(t[1]))
        roles[j] = ["gather", d, t[3]]
        if p and p[1] == d:
            counts["eligible"] += 1
            counts["changed"] += int(p != roles[j])
            amount[j] = roles[j]
        else:
            counts["reversed" if p else "missing"] += 1
    return {"late": base, "solver": amount, "amount": amount, "roles": roles}, counts


def prepare(net, image, seq, models, row, old):
    z = row["drafts"]["free"]
    late = row["drafts"]["late"]["drawing"]
    ok = late["status"] == "ok"
    if ok != (z["drawing"]["status"] == "ok"):
        raise ValueError("Changed acceptance")
    ops = old["proof"]["late"]["initial"]["ops"] if ok else []
    plans, counts = replace(
        late["geometry"]["stitches"] if ok else [], row["rules"], ops
    )
    if counts["matched"] != old["scores"]["late"]["raw_matched"]:
        raise ValueError("Wrong base")
    draws = dict.fromkeys(MODES, late)
    if ok and plans["roles"] != plans["late"]:
        _, state = context(net, image, seq, models)
        draws.update(
            realize(seq, state, z, {m: plans[m] for m in ("late", "amount", "roles")})
        )
        if draws["late"] != late:
            raise ValueError("Base replay")
        for d in draws.values():
            if d["geometry"]["stitches"] != late["geometry"]["stitches"]:
                raise ValueError("Moved address")
    return plans, counts, draws, ops


def fixed_errors(d, step, ops):
    if step["status"] != "ok":
        return None
    p = parse_output(compact(d["geometry"]), "geometry")[0]
    q = restore(p, **step["step"])
    return [j for j, t in enumerate(ops) if residual(q, t) > 3]


def score(task):
    f, meta, ref, old, baseline, draws, plans, ops = task
    if not f.exists():
        target = contour_key(*structure(json.loads(ref["geometry_text"])))
        truth = reference(ref)
        scores = {"late": old["scores"]["late"]}
        steps = {"late": baseline}
        proof = {"late": old["proof"]["late"]}
        good = draws["late"]["status"] == "ok"
        exact = int(
            good and contour_key(*structure(draws["late"]["geometry"])) == target
        )
        bad = {"late": fixed_errors(draws["late"], baseline, ops)}
        if good and len(bad["late"]) != scores["late"]["over"]:
            raise ValueError("Late errors")
        for m in MODES[1:]:
            d = draws[m]
            same = next(
                (k for k in scores if plans[m] == plans[k] and draws[k] == d), None
            )
            if same:
                scores[m] = scores[same]
                steps[m] = steps[same]
                proof[m] = proof[same]
                bad[m] = bad[same]
                continue
            step = solve(d, {"independent": plans[m]})["independent"]
            steps[m] = step
            stats, trace = evaluate(
                ref,
                target,
                truth,
                {"drawing": d, "solutions": dict.fromkeys(RULES, step)},
                exact,
            )
            scores[m] = {
                **stats["measured"],
                **{"raw_" + k: stats["raw"][k] for k in RAW},
            }
            proof[m] = {"initial": trace["initial"], "independent": trace["measured"]}
            bad[m] = fixed_errors(d, step, ops)
        fixed = {}
        for m in MODES:
            same = (
                good
                and proof["late"]["initial"]["correspondence"]
                == proof[m]["initial"]["correspondence"]
            )
            ok = bad[m] is not None and bad["late"] is not None
            u, v = (set(bad["late"]), set(bad[m])) if ok else (set(), set())
            fixed[m] = {
                "evaluated": int(ok),
                "anchor_pairs": len(ops) if ok else 0,
                "anchor_before": len(u),
                "anchor_after": len(v),
                "removed": len(u - v),
                "introduced": len(v - u),
                "changed_map": int(good and not same),
                "gains": int(scores[m]["verified"] > scores["late"]["verified"]),
                "losses": int(scores[m]["verified"] < scores["late"]["verified"]),
                "stable_gains": int(
                    same and scores[m]["verified"] > scores["late"]["verified"]
                ),
            }
        record_json(
            f,
            {
                **meta,
                "scores": scores,
                "fixed": fixed,
                "bad": bad,
                "plans": plans,
                "drawings": draws,
                "steps": steps,
                "proof": proof,
            },
        )
    x = read(f)
    if (
        any(x[k] != v for k, v in meta.items())
        or x["plans"] != plans
        or x["drawings"] != draws
    ):
        raise ValueError("Stale replay")
    return {**meta, "scores": x["scores"], "fixed": x["fixed"]}, f.name, digest(f)


def summarize(rows):
    results, tests, coverage = [], [], []
    for tag, g in groups(rows):
        for m in MODES:
            s = [x["scores"][m] for x in g]
            results.append(
                {
                    "support": tag,
                    "n": len(g),
                    "method": m,
                    **{
                        "raw_" + k: v
                        for k, v in aggregate(
                            [{k: r["raw_" + k] for k in RAW} for r in s], RAW
                        ).items()
                    },
                    **aggregate(s, FIELDS),
                }
            )
        for metric, select in (("coverage", "cover"), ("population", "population")):
            for label in sorted({r[select] for r in g}):
                sub = [r for r in g if r[select] == label]
                for m in MODES:
                    coverage.append(
                        {
                            "support": tag,
                            "n": len(g),
                            "scope": metric,
                            "subset": label,
                            "cases": len(sub),
                            "method": m,
                            **{
                                k: sum(r["info"][k] for r in sub)
                                for k in sub[0]["info"]
                            },
                            **{
                                k: sum(r["fixed"][m][k] for r in sub)
                                for k in sub[0]["fixed"][m]
                            },
                            **{
                                k: sum(r["scores"][m][k] for r in sub)
                                for k in (
                                    "valid",
                                    "complete",
                                    "directed",
                                    "t2",
                                    "verified",
                                    "exact_verified",
                                    "over",
                                    "t1_fail",
                                )
                            },
                        }
                    )
        for m, b in PAIRS:
            delta = np.array(
                [
                    [
                        (r["scores"][m][k] - r["scores"][b][k])
                        / (1e6 if k.endswith("_ppm") else 1)
                        for k in COMPARE
                    ]
                    for r in g
                ]
            )
            for k, z, ci in zip(COMPARE, delta.T, interval(delta), strict=True):
                tests.append(effect(tag, m, b, k, z, ci))
    return {"summary.csv": results, "coverage.csv": coverage, "pairs.csv": tests}


@torch.no_grad()
def run(
    features,
    data,
    serial,
    plain,
    relations,
    paired,
    refs,
    actions,
    draw,
    grade,
    out,
    first,
    workers,
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    models = heads(relations, plain, cfg)
    dm, df = inputs(draw, "all", "draw_panel_vectors")
    gm, gf = inputs(grade, "all", "grade_panel_vectors")
    af = sealed(actions, "all")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or dm["small"]
        or dm["paired"] != cfg["paired"]
        or dm["paired"] != digest(paired / "paired.json")
        or gm["refs"] != digest(refs)
        or gm["pred"] != digest(draw / "protocol.json")
        or dm["inputs"][0] != digest(actions / "all/done.json")
    ):
        raise ValueError("Different data")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **dm["helpers"],
                **gm["helpers"],
                **signature(
                    (
                        "draw_spatial_ratio",
                        "grade_spatial_ratio",
                        "draw_panel_vectors",
                        "grade_panel_vectors",
                        "grade_port_stream",
                    )
                ),
            },
            "draw": digest(draw / "all/done.json"),
            "grade": digest(grade / "all/done.json"),
            "refs": digest(refs),
            "scope": "privileged, Late frozen addresses",
        },
    )
    stamp = digest(out / "protocol.json")
    tasks = []
    n = 8 if first else 500
    for i, ref in enumerate(cohort(paired, refs)[:n], 1):
        f = out / f"case_{i:03d}.json"
        r = checked(draw, df, i)
        old = checked(grade, gf, i)
        seq = pick(checked(actions, af, i))
        if r["path"] != af[f.name] or old["input"] != df[f.name]:
            raise ValueError("Inconsistent history")
        plans, info, draws, ops = prepare(net, x[i - 1 : i], seq, models, r, old)
        s = old["scores"]["late"]
        meta = {
            "rank": i,
            "source": stamp,
            "input": df[f.name],
            "base": gf[f.name],
            "info": info,
            "cover": "complete"
            if s["raw_complete"]
            else "partial"
            if s["raw_valid"]
            else "reject",
            "population": old["population"],
            "unseen": old["unseen"],
        }
        tasks.append(
            (
                f,
                meta,
                ref,
                old,
                r["solutions"]["late"]["independent"],
                draws,
                plans,
                ops,
            )
        )
    files = {}
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for row, k, v in pool.map(score, tasks):
            files[k] = v
            rows.append(row)
            if len(files) % 25 == 0:
                print(len(files), flush=True)
    if len(rows) != n:
        raise ValueError("Lost cases")
    finish(out, "first" if first else "all", files, summarize(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "paired",
        "refs",
        "actions",
        "draw",
        "grade",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    run(**vars(ap.parse_args()))
