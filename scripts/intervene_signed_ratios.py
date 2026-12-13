"""Privileged ratio substitutions on frozen, role-correct nonmodal validation paths."""

import argparse
import json
from pathlib import Path

import torch
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_live_address import selected
from draw_panel_vectors import proposals
from draw_port_stream import checked
from free_boundary_lengths import restore
from grade_port_stream import RULES, evaluate
from grade_signed_feed import anchored
from intervene_open_gathers import interventions
from predict_pair_readout import heads
from predict_receiver import solve
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from solve_local_seam_graph import residual
from stitch_topology import contour_key, structure
from train_pair_readout import backbone
from train_panel_vectors import load
from train_signed_feed import HIGH, LOW, K

from sewable.gen.stitch_program import compact

ARMS = ("predicted", "solve_only", "both", "grid")


def ratio_grid(c):
    if not c:
        return 0
    pos = (1 - 1 / c[2] - LOW) / (HIGH - LOW) * (K - 1)
    j = max(0, min(K - 1, round(pos)))
    return [*c[:2], min(3.0, max(1.1, 1 / (1 - LOW - j * (HIGH - LOW) / (K - 1))))]


def pattern(d):
    return parse_output(compact(d["geometry"]), "geometry")[0]


def movement(p, q):
    return max(
        abs(v.vertices - q.panels[k].vertices).sum(1).max() for k, v in p.panels.items()
    )


def plans(stitches, rules, ops):
    v = interventions(stitches, rules, ops)
    if v["amount"] != v["both"] or v["role"] != rules:
        raise ValueError("Substitution changes a role")
    return v["amount"]


def select(scores):
    a = scores["plain"]
    v = a["separate"]
    return bool(
        a["prior"]["complete"] and not (v["fp"] or v["fn"]) and v["tp"] == v["donor"]
    )


def process(ctx, i, tokens, ref, original, anchor, v, exact, historical):
    net, x, cls, vec = ctx
    old = original["drawing"]
    rules = original["rules"]
    target = contour_key(*structure(json.loads(ref["geometry_text"])))
    truth = reference(ref)
    oracle = plans(old["geometry"]["stitches"], rules, anchor["ops"])
    grid = list(map(ratio_grid, oracle))

    def draw(c):
        return proposals(net, x[i - 1 : i], tokens, vec, cls, old, c)["late"]

    prior = draw(rules)
    if prior["drawing"] != old:
        raise ValueError("Prediction changed")
    base = pattern(old)
    # Replay the archived deltas against Prior, then reset the comparison to Separate.
    _, bad0 = anchored(historical, anchor, None)
    results = {}
    for arm in ARMS:
        codes = {"predicted": rules, "grid": grid}.get(arm, oracle)
        a = prior if arm in ("predicted", "solve_only") else draw(codes)
        if a["vectors"] != prior["vectors"] or a["before"] != prior["before"]:
            raise ValueError("Changed geometry inputs")
        d = a["drawing"]
        if d["status"] != "ok":
            raise ValueError("Invalid closure")
        ev = solve(d, {"independent": codes})["independent"]
        entry = {"drawing": d, "rules": codes, "solution": ev}
        z, bad = anchored(entry, anchor, bad0)
        if arm == "predicted":
            bad0 = bad
        stats, tr = evaluate(
            ref,
            target,
            truth,
            {"drawing": d, "solutions": dict.fromkeys(RULES, ev)},
            exact,
        )
        s = stats["program"]
        if arm == "predicted" and (
            entry != original or any(v[k] != j for k, j in {**s, **z}.items())
        ):
            raise ValueError("Failed baseline replay")
        if arm == "predicted":
            z.update(pinned_fix=0, pinned_harm=0)
        p = pattern(d)
        q = restore(p, **ev["step"])
        start = movement(base, p)
        step = movement(p, q)
        if step > 10.0001:
            raise ValueError("Projection limit")
        raw = [residual(p, op) for op in anchor["ops"]]
        remaining = [residual(q, op) for op in anchor["ops"]]
        if {j for j, r in enumerate(remaining) if r > 3} != bad:
            raise ValueError("Pinned mismatch")
        scores = {
            **s,
            **z,
            "pre_over": sum(r > 3 for r in raw),
            "gather_ok": int(z["tp"] == z["useful"]),
            "pinned_ok": int(not bad),
            "closure_gt10": int(start > 10.0001),
            "closure_um": round(1000 * start),
            "projection_um": round(1000 * step),
        }
        results[arm] = {
            **entry,
            "scores": scores,
            "proof": tr,
            "pre": raw,
            "post": remaining,
        }
    return results


def report(rows):
    table = []
    for label, group in (
        ("eligible", rows),
        ("failed", [r for r in rows if not r["predicted"]["scores"]["gather_ok"]]),
    ):
        if not group:
            continue
        for arm in ARMS:
            seq = [r[arm]["scores"] for r in group]
            table.append(
                {
                    "support": "other",
                    "policy": label,
                    "method": arm,
                    "n": 303,
                    "eligible": len(group),
                    **{
                        k: sum(v[k] for v in seq)
                        for k in (
                            "valid",
                            "pinned",
                            "tp",
                            "useful",
                            "pre_over",
                            "pinned_over",
                            "pinned_fix",
                            "pinned_harm",
                            "gather_ok",
                            "pinned_ok",
                            "matched",
                            "over",
                            "complete",
                            "post_complete",
                            "t1_fail",
                            "t2",
                            "verified",
                            "exact_verified",
                            "closure_gt10",
                        )
                    },
                    **{
                        k: round(sum(v[k] for v in seq) / len(seq))
                        for k in ("iou_ppm", "f1_ppm", "closure_um", "projection_um")
                    },
                    **{
                        k + "_max": max(v[k] for v in seq)
                        for k in ("closure_um", "projection_um")
                    },
                }
            )
    return table


@torch.no_grad()
def run(
    features,
    data,
    serial,
    plain,
    relations,
    fit,
    prior,
    pred,
    draw,
    grade,
    base,
    paired,
    refs,
    out,
    first,
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    vec, small = load(prior, cfg, plain, relations, fit)
    ctx = net, x, heads(relations, plain, cfg), vec
    args = [
        (pred, "predict_completed_pairs"),
        (draw, "draw_signed_feed"),
        (grade, "grade_signed_feed"),
        (base, "grade_panel_vectors"),
    ]
    (pm, pf), (dm, df), (gm, gf), (bm, bf) = [inputs(d, "all", k) for d, k in args]
    if (
        small
        or not out.resolve().is_relative_to(Path.home().resolve())
        or pm["paired"] != cfg["paired"]
        or cfg["paired"] != digest(paired / "paired.json")
        or dm["pred"] != digest(pred / "all/done.json")
        or gm["inputs"][0] != digest(draw / "protocol.json")
        or gm["inputs"][2] != digest(base / "protocol.json")
        or gm["refs"] != digest(refs)
        or bm["refs"] != gm["refs"]
    ):
        raise ValueError("Different sources")
    cases = {}
    count = complete = failed = 0
    for i in range(1, 501):
        g = checked(grade, gf, i)
        if g["population"] != "other":
            continue
        count += 1
        complete += g["scores"]["plain"]["prior"]["complete"]
        if select(g["scores"]):
            v = g["scores"]["plain"]["separate"]
            failed += int(v["tp"] != v["useful"])
            cases[i] = (v, g["exact"]["plain"], g["input"])
    if (count, complete, len(cases), failed) != (303, 62, 44, 43):
        raise ValueError("Cohort drift")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **gm["helpers"],
                **signature(
                    tuple(k for _, k in args)
                    + (
                        "intervene_open_gathers",
                        "train_signed_feed",
                        "predict_receiver",
                        "draw_live_address",
                        "draw_panel_vectors",
                        "free_boundary_lengths",
                    )
                ),
            },
            "inputs": [digest(d / "all/done.json") for d, _ in args],
            "weights": digest(prior / "done.json"),
            "refs": digest(refs),
            "paired": cfg["paired"],
            "ranks": list(cases),
        },
    )
    stamp = digest(out / "protocol.json")
    ref = cohort(paired, refs)
    rows = []
    files = {}
    for i in list(cases)[: 3 if first else None]:
        v, exact, src = cases[i]
        name = f"case_{i:03d}.json"
        path = out / name
        p = checked(pred, pf, i)
        d = checked(draw, df, i)
        b = checked(base, bf, i)
        if (
            src[0] != df[name]
            or src[2] != bf[name]
            or d["input"] != pf[name]
            or d["base"] != b["input"]
        ):
            raise ValueError("Unpaired")
        block = d["paths"]["plain"]
        original = block["entries"][block["owners"]["separate"]]
        anchor = b["proof"]["late"]["initial"]
        results = process(
            ctx,
            i,
            selected(p["plain"]),
            ref[i - 1],
            original,
            anchor,
            v,
            exact,
            block["entries"]["prior"],
        )
        record_json(
            path,
            json.loads(
                compact(
                    {"source": stamp, "rank": i, "input": gf[name], "results": results}
                )
            ),
        )
        files[name] = digest(path)
        rows.append(results)
        if len(rows) % 5 == 0:
            print(len(rows), flush=True)
    finish(out, "first" if first else "all", files, {"scores.csv": report(rows)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "fit",
        "prior",
        "pred",
        "draw",
        "grade",
        "base",
        "paired",
        "refs",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
