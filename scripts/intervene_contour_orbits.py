"""Privileged amount substitutions on exact signed plans with invariant instructions."""

import argparse
import json
from pathlib import Path

import torch
from bound_contour_orbits import limits
from classify_orbit_limits import classify
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_panel_vectors import proposals
from draw_port_stream import checked
from free_boundary_lengths import restore
from guard_cut_geometry import failures
from intervene_contact_amount import pattern, policy_ok, substitute_codes
from intervene_signed_ratios import movement
from predict_pair_readout import heads
from predict_receiver import solve
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from solve_local_seam_graph import residual
from train_pair_readout import backbone
from train_panel_vectors import load
from train_signed_feed import HIGH, LOW, K

from sewable.gen.stitch_program import compact

ARMS = ("learned", "rounded", "exact", "roles")


def quantize(r):
    i = min(K - 1, max(0, round((1 - 1 / r - LOW) * (K - 1) / (HIGH - LOW))))
    return min(3.0, max(1.1, 1 / (1 - LOW - i * (HIGH - LOW) / (K - 1))))


def variants(stitches, codes, ops):
    exact, roles, target = substitute_codes(stitches, codes, ops)
    selected = {pair(*ops[j][1:3]) for j in target}
    rounded = [
        [*r[:2], quantize(r[2])] if pair(a, b) in selected else c
        for r, c, (a, b, _) in zip(exact, codes, stitches, strict=True)
    ]
    if not policy_ok(codes, exact) or not policy_ok(codes, rounded):
        raise ValueError("Role drift")
    return {
        "learned": codes,
        "rounded": rounded,
        "exact": exact,
        "roles": roles,
    }, target


def evaluate(ctx, d, b):
    net, x, cls, vec = ctx
    i = d["rank"]
    e = d["entry"]
    owner = e["owners"]["learned"]
    base = e["drafts"][owner]
    p0 = pattern(base)
    ops = b["ops"]
    rules, target = variants(base["geometry"]["stitches"], e["rules"]["learned"], ops)
    t = d["beam"][d["pick"]]["actions"]
    cache = {}
    traces = {}
    scores = {}
    for m, plan in rules.items():
        key = compact(plan)
        if key in cache:
            scores[m] = scores[cache[key]]
            traces[m] = {"alias": cache[key]}
            continue
        cache[key] = m
        result = proposals(net, x[i - 1 : i], t, vec, cls, e["raw"], plan)["late"]
        draft = json.loads(compact(result["drawing"]))
        if (
            json.loads(compact(result["vectors"])) != e["vectors"]
            or draft["status"] != "ok"
            or draft["geometry"]["stitches"] != base["geometry"]["stitches"]
        ):
            raise ValueError("Changed vectors, invalid closure or changed seam graph")
        step = solve(draft, {"independent": plan})["independent"]
        if step["status"] != "ok":
            raise ValueError("Inspect failed projection")
        p = pattern(draft)
        v = limits(p, ops)
        if m == "learned" and (
            draft != base
            or json.loads(compact(step)) != e["steps"][owner]
            or v["single"] != b["values"][m]["single"]
            or v["within"] != b["values"][m]["within"]
        ):
            raise ValueError("Baseline replay")
        q = restore(p, **step["step"])
        final = movement(p, q)
        if final > 10.00001:
            raise ValueError("Budget exceeded")
        bad = [j for j, op in enumerate(ops) if residual(q, op) > 3]
        cut = int(bool(failures(q)))
        if not bad and not v["within"]:
            raise ValueError("Inconsistent bound")
        scores[m] = {
            "blocked": v["single_block"],
            "within": v["within"],
            "errors": len(bad),
            "cut": cut,
            "directed": int(not bad),
            "clean": int(not bad and not cut),
            "closure_gt10": int(movement(p0, p) > 10.00001),
            "target_errors": len(set(target) & set(bad)),
        }
        traces[m] = {
            "draft": draft,
            "step": step,
            "bad": bad,
            "limits": v,
            "projection": final,
        }
    return {
        "scores": scores,
        "traces": traces,
        "rules": rules,
        "target": target,
        "only": set(classify(b, e, "learned")) == {"amount"},
    }


def tables(rows):
    totals = []
    for tag, seq in (
        ("unique", rows),
        ("only_amount", [r for r in rows if r["only"]]),
        ("target", [r for r in rows if r["target"]]),
    ):
        if not seq:
            continue
        for m in ARMS:
            vals = [r["scores"][m] for r in seq]
            totals.append(
                dict(
                    support=tag,
                    n=len(seq),
                    method=m,
                    targets=sum(len(r["target"]) for r in seq),
                    **{k: sum(v[k] for v in vals) for k in vals[0]},
                    **{
                        a + "_" + k + "_" + z: sum(
                            r["scores"][m][k] - r["scores"][z][k] == d for r in seq
                        )
                        for z in ("learned", "exact")
                        for k in ("clean", "within")
                        for a, d in (("gain", 1), ("loss", -1))
                    },
                )
            )
    return {"replacement.csv": totals}


@torch.no_grad()
def run(
    features, data, serial, plain, relations, fit, weights, draw, bounds, out, first
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    vec, small = load(weights, cfg, plain, relations, fit)
    ctx = net, x, heads(relations, plain, cfg), vec
    roots = (draw, bounds)
    meta = [read(d / "protocol.json") for d in roots]
    src = [read(d / "all/done.json") for d in roots]
    hashes = [digest(d / "all/done.json") for d in roots]
    for d, m, s in zip(roots, meta, src, strict=True):
        if m["helpers"] != signature(m["helpers"]) or s["source"] != digest(
            d / "protocol.json"
        ):
            raise ValueError("Changed archive")
    if (
        small
        or cfg["pilot"]
        or meta[0]["paired"] != cfg["paired"]
        or meta[0]["weights"][:4]
        != [digest(d / "done.json") for d in (plain, relations, fit, weights)]
        or meta[1]["sources"][0] != hashes[0]
        or not out.resolve().is_relative_to(Path.home().resolve())
    ):
        raise ValueError("Cohort mismatch")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "sources": hashes,
            "helpers": signature(
                (
                    "intervene_contact_amount",
                    "classify_orbit_limits",
                    "bound_contour_orbits",
                    "intervene_signed_ratios",
                    "predict_receiver",
                    "draw_panel_vectors",
                    "free_boundary_lengths",
                    "train_signed_feed",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    if not first:
        pilot = read(out / "first/done.json")
        if pilot["source"] != stamp:
            raise ValueError("Pilot drift")
    files = {}
    rows = []
    for i in range(113, 501):
        b = checked(bounds, src[1]["files"], i)
        if not b["signed"] or b["gathers"] != "other" or b["ambiguous"]:
            continue
        name = f"case_{i:03d}.json"
        if not first and len(rows) < 8:
            row = checked(out, pilot["files"], i)
        else:
            d = checked(draw, src[0]["files"], i)
            row = dict(
                rank=i,
                source=stamp,
                design=b["design"],
                inputs=[s["files"][name] for s in src],
                **evaluate(ctx, d, b),
            )
            record_json(out / name, json.loads(compact(row)))
        if row["inputs"] != [s["files"][name] for s in src]:
            raise ValueError("Input drift")
        rows.append(row)
        files[name] = digest(out / name)
        if first and len(rows) == 8:
            break
    if len(rows) != (8 if first else 36):
        raise ValueError("Incomplete")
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
        "draw",
        "bounds",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
