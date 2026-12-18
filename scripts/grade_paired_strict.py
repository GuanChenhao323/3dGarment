"""Assess fixed and rematched reference rules on both autonomous drawing arms."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from close_program_balance import restore
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_paired_strict import LIMITS, PLAN, POLICIES, REPLAY, source
from draw_port_stream import checked
from draw_strict_sources import satisfies
from grade_program_peers import study
from grade_strict_sources import DRAWN
from paired_controls import references
from paired_program_peers import DEVELOPMENT, archive, locked
from predict_stitch_program import digest
from project_stitch_addresses import ARMS, answers
from rematch_coupled_images import changes
from score_rule_recovery import expected, score
from score_stitch_program import checked as check
from score_stitch_program import matched_ops, parse_output, reference
from seam_fragments import signature
from solve_local_seam_graph import residual
from stitch_topology import contour_key, structure
from trace_balance_closure import SCORED

from sewable.core.constraints import Constraint, ConstraintGraph
from sewable.eval.metrics import panel_iou_cd, stitch_f1
from sewable.eval.sewability import intent_transfer, t2_from_report

PICKS = "4ebd9000fb20f20793f9fbdb7448e51bb1cb7c7754594c8a6fbf958a61592cd7"
PREVIOUS = "db495f77ee7a3f79449188309b193e9c3dccb5ce21110a539e18a8675c6cf166"
FIELDS = (
    "rejected",
    "failed",
    "swaps",
    "motion_um",
    "past_ten",
    "predicted",
    "targets",
    "initial",
    "fixed_t2",
    "repair",
    "harm",
    "matched",
    "hit",
    "complete",
    "no_match",
    "t2",
    "cut",
    "clean",
    "own",
    "instructions",
    "joint",
    "iou_ppm",
    "f1_ppm",
    "lost",
    "gained",
    "reassigned",
)


def restore_graph(p, links, truth):
    graph = ConstraintGraph()
    for i, (s, v) in enumerate(zip(p.stitches, links, strict=True)):
        a, b = tuple(s.a), tuple(s.b)
        if i != v["stitch"]:
            raise ValueError("Wrong stitch order")
        meta = {"source": v["source"], "stitch": i}
        if v["source"] == "unmatched" and v["gt"] is None:
            args = {"a": a, "b": b}
            meta["intent_missing"] = True
            kind = "seam_equal"
        elif v["source"] == "gt_match":
            u, w = map(tuple, v["gt"])
            r = truth.seam_relation_for_stitch(u, w)
            if r.id != v["gt_constraint"] or pair(r.args["a"], r.args["b"]) != pair(
                u, w
            ):
                raise ValueError("Changed independent declaration")
            args = dict(r.args)
            args["a"], args["b"] = (a, b) if tuple(args["a"]) == u else (b, a)
            kind = r.type
            meta.update(gt_id=r.id, gt_edges=v["gt"])
        else:
            raise ValueError("Model declaration in evaluation")
        if kind != v["type"]:
            raise ValueError("Wrong type")
        graph.add(Constraint(kind, args, "derived", id=f"d:{i}", meta=meta))
    return graph


def t2(q, graph):
    report, passes, seen = check(q, graph)
    keys = {pair(s.a, s.b) for s in q.stitches}
    valid = int(bool(matched_ops(graph)) and keys == seen and t2_from_report(report))
    return valid, int(report["summary"]["T1"]["status"] == "fail"), passes, seen


def rematch(q, target):
    gt, truth = target
    shape = panel_iou_cd(q, gt)
    f = stitch_f1(q, gt, matching=shape)
    graph, info = intent_transfer(q, gt, truth, matching=shape)
    if info["n_declared"] or info["n_gt_match"] > f["tp"]:
        raise ValueError("Non-independent match")
    return (
        info["per_stitch"],
        round(1e6 * shape["iou_mean"]),
        round(1e6 * f["f1"]),
        graph,
    )


def old_shape(tag, history, scored, direct):
    owner = history["choices"][tag]["owner"]
    links = (
        direct["proofs"]["direct"]["links"]
        if owner == "emitted"
        else scored["new_matches"][owner]["links"]
    )
    v = scored["scores"]["own"][tag]
    return links, v["iou_ppm"], v["f1_ppm"]


def geometry(p, x, target, first, base, matches, reuse):
    q = p if x is None else restore(p, x["vertices"])
    old, old_graph = first
    gt, truth = target
    fixed, cut, success, seen = base if x is None else t2(q, old_graph)
    if reuse is None:
        links, iou, f1, graph = rematch(q, target)
    else:
        links, iou, f1 = reuse
        graph = restore_graph(q, links, truth) if links != old else old_graph
    if links == old:
        fresh = fixed
    else:
        fresh, after_cut, _, _ = t2(q, graph)
        if after_cut != cut:
            raise ValueError("Cut changed with assignment")
    ops = matched_ops(graph)
    hit = sum(residual(q, z) <= 3 for z in ops)
    complete = int(len(ops) == len(p.stitches) == len(gt.stitches) > 0)
    delta = changes(old, links)
    if len(ops) != delta["post_matched"]:
        raise ValueError("Assignment count")
    motion = x["motion"] if x else 0.0
    initial = len(matches)
    shared = matches & seen & base[3]
    g = dict.fromkeys(FIELDS, 0)
    g.update(
        swaps=int(x is not None),
        past_ten=int(motion > 10.00001),
        motion_um=round(1000 * motion),
        predicted=len(p.stitches),
        targets=len(gt.stitches),
        initial=initial,
        fixed_t2=fixed,
        repair=len((success - base[2]) & shared),
        harm=len((base[2] - success) & shared),
        matched=len(ops),
        hit=hit,
        complete=complete,
        no_match=int(not ops),
        t2=fresh,
        cut=cut,
        clean=int(complete and fresh and not cut and hit == len(ops)),
        iou_ppm=iou,
        f1_ppm=f1,
        **{k: delta[k] for k in ("lost", "gained", "reassigned")},
    )
    return g, links, q


def assess(text, arm, data, target, raw, initial, prior):
    labels = {f"{m}_{limit}": (m, limit) for limit in LIMITS for m in POLICIES[arm]}
    if data is None:
        if raw["status"] != "generation_rejected":
            raise ValueError("New rejection")
        z = {
            **dict.fromkeys(FIELDS, 0),
            "rejected": 1,
            "targets": len(target[0].stitches),
        }
        return {"rows": {m: dict(z) for m in ("raw", *labels)}, "proof": {}}
    if data["choices"].keys() != labels.keys():
        raise ValueError("Incomplete design")
    p, _, _ = parse_output(text, arm)
    stitches = json.loads(text)["stitches"]
    terms = expected(*target)
    graph = restore_graph(p, initial, target[1])
    base = t2(p, graph)
    matched = {pair(*s[1:3]) for s in matched_ops(graph)}
    origin = (initial, round(1e6 * float(raw["iou"])), round(1e6 * float(raw["f1"])))

    def evaluate(x, seed):
        return geometry(p, x, target, (initial, graph), base, matched, seed)

    cache = {"raw": evaluate(None, origin)}
    r = cache["raw"][0]
    if r["cut"] != data["raw_cut"] or any(
        r[k] != int(raw[f])
        for k, f in (
            ("cut", "t1_fail"),
            ("matched", "matched"),
            ("t2", "t2"),
            ("complete", "complete"),
            ("predicted", "n_pred"),
            ("targets", "n_gt"),
        )
    ):
        raise ValueError("Failed raw replay")
    seeds = {}
    if prior:
        for m in REPLAY:
            owner = data["choices"][f"{m}_40"]["shape"]
            if owner != "raw":
                seeded = old_shape(m, *prior)
                if seeds.setdefault(owner, seeded) != seeded:
                    raise ValueError("Shared shape changed")
    for tag, x in data["shapes"].items():
        cache[tag] = evaluate(x, seeds.get(tag))
    out = {"raw": r}
    for label, (m, limit) in labels.items():
        pick = data["choices"][label]
        z, links, q = cache[pick["shape"]]
        ops = data["rules"][source(m)]
        valid = score(terms, stitches, ops, links)["all"]
        own = satisfies(q, ops)
        if (
            valid["match"] != z["matched"]
            or valid["complete"] != z["complete"]
            or z["motion_um"] > 1000 * limit
            or (z["swaps"] and (not own or z["cut"] or pick["failed"]))
        ):
            raise ValueError("Invalid selection")
        joint = own * z["clean"] * valid["full_rule"]
        row = {
            **z,
            "failed": pick["failed"],
            "joint": joint,
            "own": own,
            "instructions": valid["full_rule"],
        }
        if prior and limit == 40 and m in REPLAY:
            old = prior[1]["scores"]["own"][m]
            if any(row[k] != old[k] for k in old.keys() & row.keys()):
                raise ValueError("Changed prior scores")
        out[label] = row
    return {"rows": out, "proof": {k: v[1] for k, v in cache.items()}}


def run(val, refs, draw, lookup, root, first):
    cases, _, df, lf = study(val, refs, draw, lookup)
    _, texts, _ = answers(val.parent / "paired", val, False)
    b = root / "edge_balance"
    src = b / "paired_strict"
    old = b / "strict_sources"
    direct = b / "closure/grade"
    a, idx = inputs(src, "all", "draw_paired_strict")
    _, hf = inputs(old, "all", "draw_strict_sources")
    _, sf = inputs(old / "grade", "all", "grade_strict_sources")
    _, cf = inputs(direct, "all", "score_program_balance")
    locks = [PICKS, DRAWN, PREVIOUS, SCORED]
    if [
        digest(path / "all/done.json") for path in (src, old, old / "grade", direct)
    ] != locks or digest(PLAN) != a["plan"]:
        raise ValueError("Changed cohort")
    seal = locked(val / "graded.json", DEVELOPMENT)
    with (val / "grade/scores.csv").open() as file:
        raw = {
            (int(r["rank"]), r["arm"]): r
            for r in csv.DictReader(file)
            if r["method"] == "raw"
        }
    if len(raw) != 1000:
        raise ValueError("Missing raw cases")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "locks": locks,
        "raw": seal["scores"],
        "reference": digest(refs),
        "plan": a["plan"],
        "helpers": {
            **a["helpers"],
            **signature(
                (
                    "draw_paired_strict",
                    "grade_strict_sources",
                    "score_rule_recovery",
                    "score_stitch_program",
                    "rematch_coupled_images",
                    "stitch_topology",
                    "paired_controls",
                )
            ),
        },
        "eval": {
            k: digest(Path("sewable/eval") / (k + ".py"))
            for k in ("metrics", "sewability")
        },
    }
    targets = references(cases[:8] if first else cases, "val", refs)

    def evaluate(i, name):
        d = checked(src, idx, i)
        lookup_row = checked(lookup, lf, i)
        prior = (
            checked(old, hf, i),
            checked(old / "grade", sf, i),
            checked(direct, cf, i),
        )
        if (
            d["input"][:2] != [df[name], hf[name]]
            or prior[1]["input"][:2] != [hf[name], cf[name]]
            or lookup_row["input"] != df[name]
        ):
            raise ValueError("Mismatched generator")
        ref = targets[cases[i - 1]["garment_id"]]
        tag = hashlib.sha256(
            repr(contour_key(*structure(json.loads(ref["geometry_text"])))).encode()
        ).hexdigest()
        target = reference(ref)
        z = {}
        for arm in ARMS:
            z[arm] = assess(
                texts[arm][i - 1],
                arm,
                d["arms"][arm],
                target,
                raw[i, arm],
                lookup_row["proof"][arm].get("initial"),
                prior if arm == "program" else None,
            )
        return {
            "input": [f[name] for f in (idx, hf, sf, cf, lf)],
            "topology": tag,
            "arms": z,
        }

    archive(src / "grade", stamp, first, evaluate)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "refs", "draw", "lookup", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
