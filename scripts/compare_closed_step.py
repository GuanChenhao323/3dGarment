"""Privileged feasibility after exchanging the internal update for one guarded solve."""

import argparse
import json
from pathlib import Path

from anonymous_pattern import supervision
from audit_direct_feasibility import solve
from audit_gather_conflicts import merge
from audit_stitch_novelty import records
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import decode
from guard_cut_geometry import failures
from minimum_seam_radius import isolated
from predict_stitch_program import digest, record_json
from probe_free_boundary import radius
from score_coupled_images import displacement
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual

from sewable.gen.stitch_program import compact, expand
from sewable.gen.train import target_of

MODES = ("free", "linked")
BASE = {"free": "draft", "linked": "linked_draft"}


def score(p, ref, pred, ops):
    q, step = decode(p, ops, turn=True, interior=any(t[0] != "seam_equal" for t in ops))
    dist = displacement(p, q)
    if dist > 10.00001 or failures(q) - failures(p):
        raise ValueError("Guard")
    res, _ = solve(q, ref)
    joint = solve(q, merge(ref, pred))[0]["feasible"] if res["feasible"] else 0
    return {
        "feasible": res["feasible"],
        "joint": joint,
        "over": sum(int(residual(q, t) > 3) for t in ref),
        "t1_fail": int(bool(failures(q))),
        "shift_um": round(1000 * dist),
    }, step


def check(d, g, b, ref, m):
    draft = d["drawings"][BASE[m]]["geometry"]
    p = parse_output(compact(draft), "geometry")[0]
    pred = expand(draft, g["entry"]["rules"]["independent"])
    bound = b["bounds"][m]["blocked"]["20"]
    # A single larger solve is a diagnostic with reference access, without the two-stage guard.
    sol = None if isolated(p, ref, 20.01)[1] else radius(p, ref, True)
    within = int(sol is not None and sol["radius"] <= 20.00001)
    if (
        int(sol is not None and sol["radius"] <= 10.00001)
        != d["scores"][BASE[m]]["feasible"]
    ):
        raise ValueError("Old solve mismatch")
    scores = {}
    proof = {}
    for k, ops in (("predicted", pred), ("declared", ref)):
        v, step = score(p, ref, pred, ops)
        if bound and v["feasible"]:
            raise ValueError("Straight bound")
        scores[k] = v
        proof[k] = step
    if bound and within:
        raise ValueError("Bound contradicted")
    v = d["scores"][m]
    post = parse_output(compact(d["drawings"][m]["geometry"]), "geometry")[0]
    scores["trained"] = {k: v[k] for k in ("feasible", "joint", "over")}
    scores["trained"].update(
        t1_fail=int(bool(failures(post))), shift_um=round(1000 * displacement(p, post))
    )
    return {"scores": scores, "within": within, "proof": proof, "large": sol}


def summarize(rows):
    table = []
    for tag, h in (
        ("all", rows),
        ("other", [r for r in rows if r["population"] == "other"]),
    ):
        if not h:
            continue
        for m in MODES:
            v = [r[m]["scores"] for r in h]
            for k in ("trained", "predicted", "declared"):
                delta = [r[k]["feasible"] - r["trained"]["feasible"] for r in v]
                table.append(
                    {
                        "support": "unseen",
                        "n": len(rows),
                        "subset": tag,
                        "cases": len(h),
                        "method": m,
                        "policy": k,
                        "single_20": sum(r[m]["within"] for r in h),
                        **{key: sum(r[k][key] for r in v) for key in v[0][k]},
                        "gain": delta.count(1),
                        "loss": delta.count(-1),
                        "tie": delta.count(0),
                    }
                )
    return table


def run(paired, replay, draw, bound, out, first):
    part = "first" if first else "all"
    meta, df = inputs(draw, part, "check_closed_targets")
    rm, gf = inputs(replay, "all", "replay_unseen_actions")
    bm, bf = inputs(bound, part, "audit_closed_reach")
    src = paired / "program.val.jsonl"
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or not rm["program"] == bm["program"] == digest(src)
        or meta["archives"][0] != digest(replay / "all/done.json")
        or bm["parents"][1] != digest(draw / "protocol.json")
    ):
        raise ValueError("Input mismatch")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **bm["helpers"],
                **signature(
                    (
                        "audit_closed_reach",
                        "probe_free_boundary",
                        "score_coupled_images",
                        "free_boundary_lengths",
                        "audit_direct_feasibility",
                        "audit_gather_conflicts",
                    )
                ),
            },
            "parents": [digest(z / "protocol.json") for z in (replay, draw, bound)],
            "privileged": "known actions and reference scoring, declared first step and single 20 mm solve use reference constraints",
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    rows = []
    for i, item in enumerate(records(src), 1):
        f = out / f"case_{i:03d}.json"
        if f.name not in bf:
            continue
        d, g, b = [checked(z, s, i) for z, s in ((draw, df), (replay, gf), (bound, bf))]
        if (
            item["split"] != "val"
            or b["input"] != df[f.name]
            or d["input"] != gf[f.name]
        ):
            raise ValueError("Unpaired")
        obj = json.loads(target_of(item))
        anon, _, _, _, _, order, codes = supervision(obj)
        ref = expand(anon, [codes[j] for j in order])
        row = {
            "source": stamp,
            "rank": i,
            "input": bf[f.name],
            "population": g["population"],
            **{m: check(d, g, b, ref, m) for m in MODES},
        }
        record_json(f, json.loads(compact(row)))
        files[f.name] = digest(f)
        rows.append(row)
        if len(rows) % 20 == 0:
            print(len(rows), flush=True)
    if len(rows) != (8 if first else 111):
        raise ValueError("Lost input")
    finish(out, part, files, {"summary.csv": summarize(rows)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "replay", "draw", "bound", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
