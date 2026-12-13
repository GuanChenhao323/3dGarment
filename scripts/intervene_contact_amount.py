"""Reference-only interventions anchored to the learned contact-order drawing."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import torch
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_contact_continuations import SIZE
from draw_panel_vectors import proposals
from draw_port_stream import checked
from free_boundary_lengths import optimize, restore
from free_pair_readout import project
from grade_contact_tables import kind, reason, substitute
from grade_direct_control import aggregate
from grade_port_stream import FIELDS
from grade_stitch_vertex import as_trace
from guard_cut_geometry import failures
from intervene_signed_ratios import movement
from predict_pair_readout import heads
from predict_stitch_program import digest, read, record_json
from project_contact_tables import instructions
from run_free_boundary import grade, mapping_of
from score_coupled_images import cohort
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual
from train_pair_readout import backbone
from train_panel_vectors import load

from sewable.gen.stitch_program import compact

ARMS = ("learned", "late", "early", "all_gathers", "declared")
COMPARISONS = (
    ("late", "learned"),
    ("early", "learned"),
    ("early", "late"),
    ("all_gathers", "early"),
    ("declared", "all_gathers"),
)
CTX = None


def substitute_codes(stitches, pred, ops):
    ref = {pair(*op[1:3]): op for op in ops}
    if len(ref) != len(ops):
        raise ValueError("Duplicate reference address")
    amount = []
    gathers = []
    target = []
    for (a, b, _), rule in zip(stitches, pred, strict=True):
        op = ref.pop(pair(a, b), None)
        correct = ratio = rule
        if op:
            if op[0] == "gather":
                side = [a, b].index(op[1])
                correct = ["gather", side, op[3]]
                if rule and rule[1] == side and kind(op) == "other_gather":
                    ratio = correct
                    target.append(pair(a, b))
            else:
                correct = 0
        amount.append(ratio)
        gathers.append(correct)
    if ref:
        raise ValueError("Reference address outside drawing")
    return amount, gathers, [j for j, t in enumerate(ops) if pair(*t[1:3]) in target]


def policy_ok(a, b):
    return len(a) == len(b) and all(
        (x[:2] if x else 0) == (y[:2] if y else 0) for x, y in zip(a, b, strict=True)
    )


def pattern(d):
    return parse_output(compact(d["geometry"]), "geometry")[0]


def feasibility(p, ops):
    z = optimize(p, ops, hard=True)
    if z is None:
        return {"bucket": "infeasible", "mm": None}
    return {
        "bucket": "outside" if z["radius"] > 10.00001 else "inside",
        "mm": z["radius"],
    }


def measure(p, ev, anchor, ctx, complete, exact):
    if ev["status"] != "ok":
        return {**dict.fromkeys(FIELDS, 0), ev["status"]: 1}, None, None, None
    q = restore(p, **ev["step"])
    distance = movement(p, q)
    cut = failures(q)
    if distance > 10.00001 or cut - failures(p):
        raise ValueError("Invalid projected step")
    before = {j for j, t in enumerate(anchor["oracle"]) if residual(p, t) > 3}
    after = {j for j, t in enumerate(anchor["oracle"]) if residual(q, t) > 3}
    v = dict.fromkeys(FIELDS, 0)
    good = int(bool(complete) and not after)
    v.update(
        valid=1,
        complete=complete,
        matched=len(anchor["oracle"]),
        over=len(after),
        fixed=len(before - after),
        harmed=len(after - before),
        directed=good,
        t1_fail=int(bool(cut)),
        cut_directed=int(good and not cut),
    )
    post, proof = grade(q, ctx, anchor, v)
    v.update(post, exact_verified=exact * post["verified"])
    return v, proof, sorted(after), distance


def assess(job):
    row, baseline, ref, stamp, hashes = job
    i = row["rank"]
    result = {
        "rank": i,
        "source": stamp,
        "inputs": hashes,
        "design": ref["design_id"],
        "support": baseline["support"],
        "gathers": baseline["gathers"],
        "signed": baseline["signed"],
    }
    start = baseline["scores"]["learned"]
    e = row["entry"]
    if e["status"] != "ok":
        if not start["generation_rejected"]:
            raise ValueError("Missing prediction")
        return {
            **result,
            "scores": dict.fromkeys(ARMS, start),
            "target": [],
            "role_ok": False,
            "trace": {},
        }
    net, x, cls, vec = CTX
    t = row["beam"][row["pick"]]["actions"]
    owner = e["owners"]["learned"]
    old = e["drafts"][owner]
    codes = e["rules"]["learned"]
    base = pattern(old)
    fixed = as_trace(baseline["proof"][owner]["initial"])
    ops = fixed["oracle"]
    amount, all_rules, target = substitute_codes(
        old["geometry"]["stitches"], codes, ops
    )
    if not policy_ok(codes, amount):
        raise ValueError("Wrong amount-only control")
    result.update(
        role_ok=policy_ok(codes, all_rules), target=target, kinds=[kind(z) for z in ops]
    )
    scope = start["complete"] and result["gathers"] == "other"
    drafts = {compact(codes): old}
    if target or all_rules != codes or i <= SIZE + 8:
        for rules in (codes, amount, all_rules):
            k = compact(rules)
            if k in drafts and rules is not codes:
                continue
            pred = proposals(net, x[i - 1 : i], t, vec, cls, e["raw"], rules)["late"]
            d = json.loads(compact(pred["drawing"]))
            if json.loads(compact(pred["vectors"])) != e["vectors"] or (
                rules is codes and d != old
            ):
                raise ValueError("Changed vector or original drawing")
            drafts[k] = d
    orig = restore(base, **e["steps"][owner]["step"])
    bad = [j for j, z in enumerate(ops) if residual(orig, z) > 3]
    if len(bad) != start["over"] or len(ops) != start["matched"]:
        raise ValueError("Different anchor")
    ctx = None
    scores = {}
    trace = {}
    shared = {}
    drawings = {}
    bounds = {}
    for arm, plan, req in zip(
        ARMS,
        (codes, codes, amount, all_rules, all_rules),
        (codes, amount, amount, all_rules, all_rules),
        strict=True,
    ):
        d = drafts[compact(plan)]
        if d["status"] != "ok":
            scores[arm] = {**dict.fromkeys(FIELDS, 0), "generation_rejected": 1}
            trace[arm] = {"bad": None, "draft": d}
            continue
        rules = instructions(d["geometry"], req)
        if arm == "declared":
            rules = substitute(rules, ops)
        token = (compact(d), compact(rules))
        if token in shared:
            alias = shared[token]
            scores[arm] = scores[alias]
            trace[arm] = {**trace[alias], "alias": alias}
            continue
        shared[token] = arm
        p = pattern(d)
        draw_key = drawings.setdefault(token[0], arm)
        if scope and draw_key == arm:
            bounds[arm] = feasibility(p, ops)
        if arm == "learned":
            solution = e["steps"][owner]
            v = start
            proof = None
            after = bad
            distance = movement(base, orig)
            if (i <= SIZE + 8 or target) and json.loads(
                compact(project({"m": rules}, p)["m"])
            ) != solution:
                raise ValueError("Projection replay changed")
        else:
            solution = project({"m": rules}, p)["m"]
            if ctx is None:
                ctx = mapping_of(base, ref, fixed)
            v, proof, after, distance = measure(
                p, solution, fixed, ctx, start["complete"], baseline["signed"]
            )
        scores[arm] = v
        trace[arm] = {
            "bad": after,
            "closure_um": round(movement(base, p) * 1000),
            "projection_um": None if distance is None else round(distance * 1000),
            "radius": bounds.get(draw_key),
            "step": solution,
            "proof": proof,
            "drawing": draw_key,
        }
        if draw_key == arm and arm != "learned":
            trace[arm]["draft"] = d
    return {
        **result,
        "scores": scores,
        "trace": trace,
        "amount": amount,
        "all_rules": all_rules,
    }


def groups(rows):
    yield "all", rows
    for k in ("other", "modal", "none"):
        yield k, [v for v in rows if v["gathers"] == k]
    yield "unseen", [v for v in rows if v["support"] == "unseen"]
    yield "target", [v for v in rows if v["target"]]
    complete = [
        v
        for v in rows
        if v["scores"]["learned"]["complete"] and v["gathers"] == "other"
    ]
    yield "complete_other", complete
    aligned = [r for r in complete if r["role_ok"]]
    yield "aligned", aligned
    yield "aligned_exact", [r for r in aligned if r["signed"]]


def tables(rows):
    totals = []
    paired = []
    for tag, seq in groups(rows):
        if not seq:
            continue
        base = {"support": tag, "n": len(seq)}
        for arm in ARMS:
            v = [r["scores"][arm] for r in seq]
            trace = [r["trace"][arm] for r in seq if r["trace"]]
            limits = [u["radius"]["bucket"] for u in trace if u.get("radius")]
            dist = [u["closure_um"] for u in trace if "closure_um" in u]
            totals.append(
                {
                    **base,
                    "method": arm,
                    **aggregate(v, FIELDS),
                    "spr": sum(t["t2"] * (1 - t["t1_fail"]) for t in v),
                    "target": sum(len(r["target"]) for r in seq),
                    "target_bad": sum(
                        sum(
                            j
                            in (
                                r["trace"][arm]["bad"]
                                if r["trace"][arm]["bad"] is not None
                                else r["target"]
                            )
                            for j in r["target"]
                        )
                        for r in seq
                        if r["target"]
                    ),
                    "closure_changed": sum(z > 0 for z in dist),
                    "closure_gt10": sum(z > 10000 for z in dist),
                    "max_um": max(dist, default=0),
                    "projection_um": max(
                        (
                            z["projection_um"] or 0
                            for z in trace
                            if "projection_um" in z
                        ),
                        default=0,
                    ),
                    **{
                        "lp_" + k: limits.count(k)
                        for k in ("inside", "outside", "infeasible")
                    },
                    **{
                        "first_" + k: sum(reason(t) == k for t in v)
                        for k in (
                            "rejected",
                            "incomplete",
                            "residual",
                            "cut",
                            "rematch",
                            "t2_failure",
                            "pass",
                        )
                    },
                }
            )
        for a, b in COMPARISONS:
            change = {
                "paired": 0,
                "unavailable": 0,
                "repaired": 0,
                "introduced": 0,
                "target_repaired": 0,
                "target_introduced": 0,
            }
            for r in seq:
                if not r["trace"]:
                    continue
                x, y = [r["trace"][m]["bad"] for m in (a, b)]
                if x is None or y is None:
                    change["unavailable"] += 1
                    continue
                change["paired"] += 1
                fix = set(y) - set(x)
                harm = set(x) - set(y)
                change["repaired"] += len(fix)
                change["introduced"] += len(harm)
                change["target_repaired"] += len(fix.intersection(r["target"]))
                change["target_introduced"] += len(harm.intersection(r["target"]))
            for k in (
                "verified",
                "t2",
                "exact_verified",
                "t1_fail",
                "iou_ppm",
                "f1_ppm",
            ):
                diff = [r["scores"][a][k] - r["scores"][b][k] for r in seq]
                paired.append(
                    {
                        **base,
                        "method": a,
                        "base": b,
                        "metric": k,
                        "higher": sum(z > 0 for z in diff),
                        "lower": sum(z < 0 for z in diff),
                        "tied": diff.count(0),
                        "total": sum(diff),
                        **change,
                    }
                )
    return {"scores.csv": totals, "moves.csv": paired}


@torch.no_grad()
def run(
    features,
    data,
    serial,
    plain,
    relations,
    fit,
    weights,
    paired,
    refs,
    draw,
    graded,
    out,
    first,
    workers,
):
    global CTX
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    vec, small = load(weights, cfg, plain, relations, fit)
    CTX = (net, x, heads(relations, plain, cfg), vec)
    roots = (draw, graded)
    meta = [read(d / "protocol.json") for d in roots]
    src = [read(d / "all/done.json") for d in roots]
    for d, m, s in zip(roots, meta, src, strict=True):
        if m["helpers"] != signature(m["helpers"]) or s["source"] != digest(
            d / "protocol.json"
        ):
            raise ValueError("Changed archive")
    if (
        small
        or cfg["pilot"]
        or not 1 <= workers <= 4
        or not out.resolve().is_relative_to(Path.home().resolve())
        or not meta[0]["paired"] == cfg["paired"] == digest(paired / "paired.json")
        or meta[1]["source"] != digest(draw / "all/done.json")
        or meta[1]["refs"] != digest(refs)
        or meta[0]["weights"][:4]
        != [digest(d / "done.json") for d in (plain, relations, fit, weights)]
    ):
        raise ValueError("Mixed studies")
    cases = cohort(paired, refs)
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "sources": [digest(d / "all/done.json") for d in roots],
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "draw_role_amount",
                    "grade_role_amount",
                    "draw_panel_vectors",
                    "train_panel_vectors",
                    "train_pair_readout",
                    "project_contact_tables",
                    "grade_contact_tables",
                    "score_stitch_program",
                    "run_free_boundary",
                    "free_boundary_lengths",
                    "free_pair_readout",
                    "intervene_signed_ratios",
                    "grade_stitch_vertex",
                    "grade_direct_control",
                    "draw_contact_continuations",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    if not first:
        pilot = read(out / "first/done.json")
        if pilot["source"] != stamp:
            raise ValueError("Pilot drift")
    inputs = {}
    jobs = []
    for i in range(SIZE + 1, 1 + (SIZE + 8 if first else 500)):
        name = f"case_{i:03d}.json"
        d, g = [
            checked(root, s["files"], i) for root, s in zip(roots, src, strict=True)
        ]
        inputs[name] = [s["files"][name] for s in src]
        if g["input"] != inputs[name][0] or g["design"] != cases[i - 1]["design_id"]:
            raise ValueError("Changed design")
        if not first and i <= SIZE + 8:
            checked(out, pilot["files"], i)
        else:
            jobs.append((d, g, cases[i - 1], stamp, inputs[name]))
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=get_context("fork")
    ) as pool:
        for v in pool.map(assess, jobs):
            record_json(out / f"case_{v['rank']:03d}.json", json.loads(compact(v)))
            if v["rank"] % 8 == 0:
                print(v["rank"], flush=True)
    files = {}
    rows = []
    for name, h in inputs.items():
        r = read(out / name)
        if r["source"] != stamp or r["inputs"] != h:
            raise ValueError("Different inputs")
        rows.append(r)
        files[name] = digest(out / name)
    finish(out, "first" if first else "all", files, tables(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "fit",
        "weights",
        "paired",
        "refs",
        "draw",
        "graded",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    run(**vars(ap.parse_args()))
