"""Blind relinearization of independent 8B drawings using four unchanged request streams."""

import argparse
from pathlib import Path

import numpy as np
from bound_paired_assignments import DRAW
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, record_json
from refine_seam_steps import refine
from score_coupled_images import displacement
from score_stitch_program import ERRORS, parse_output
from seam_fragments import signature
from select_by_draft import ARMS, predictions

from sewable.gen.stitch_program import compact

# Reuse the length slot of the fixed scorer for Mixed. Its coverage is inapplicable.
NAMES = {
    "equal": "equal",
    "length": "mixed",
    "procedure": "procedure",
    "emitted": "emitted",
}


def source_item(raw, projected):
    if "invalid" in raw:
        if raw != projected:
            raise ValueError("Rejection drift")
        return raw
    v = raw["variants"]
    slots = {k: v[val["owner"]] if "owner" in val else val for k, val in v.items()}
    if slots["procedure"] != projected["variants"]["procedure"]:
        raise ValueError("Table control drift")
    slots["length"] = projected["variants"]["mixed"]
    return {"coverage": raw["coverage"], "variants": slots}


def solve(text, arm, source):
    try:
        p, emitted, _ = parse_output(text, arm)
    except ERRORS as exc:
        if source != {"invalid": str(exc)}:
            raise ValueError("Rejection drift") from exc
        return source
    keys = sorted(pair(s.a, s.b) for s in p.stitches)
    variants = {}
    memo = {}
    for k, base in source["variants"].items():
        ops = base.get("operations")
        if k == "emitted" and compact(ops) != compact(emitted):
            raise ValueError("Native instructions changed")
        if ops is None:
            if base["status"] != "relation_rejected":
                raise ValueError("Missing requests")
            variants[k] = base
            continue
        if [pair(*x[1:3]) for x in ops] != keys:
            raise ValueError("Address drift")
        token = compact(ops)
        if token not in memo:
            try:
                q, trace = refine(p, ops)
            except (ArithmeticError, ValueError, np.linalg.LinAlgError) as e:
                memo[token] = {
                    "status": "solver_failed",
                    "reason": str(e),
                    "operations": ops,
                }
            else:
                motion = displacement(p, q)
                if not motion <= 10.00001:
                    raise ValueError("Budget")
                memo[token] = {
                    "status": "ok",
                    "motion": motion,
                    "vertices": {n: v.vertices.tolist() for n, v in q.panels.items()},
                    "operations": ops,
                    "trace": trace,
                }
        variants[k] = memo[token]
    return {"coverage": source["coverage"], "variants": variants}


def run(validation, draw, head, first):
    out = head / "refined"
    if (
        not out.resolve().is_relative_to((Path.home() / "sim_outputs").resolve())
        or digest(draw / "all/done.json") != DRAW
    ):
        raise ValueError("Study drift")
    pm, pf = inputs(head / "project", "all", "solve_draft_amounts")
    _, df = inputs(draw, "all", "project_stitch_addresses")
    _, mf = inputs(head / "mix", "all", "compose_draft_amounts")
    if pm["draw"] != DRAW or pm["mix"] != digest(head / "mix/all/done.json"):
        raise ValueError("Wrong projection")
    data, text = predictions(validation)
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "project": digest(head / "project/all/done.json"),
            "draw": DRAW,
            "slots": NAMES,
            "helpers": signature(
                (
                    "refine_seam_steps",
                    "solve_local_seam_graph",
                    "select_by_draft",
                    "score_stitch_program",
                    "solve_draft_amounts",
                    "project_stitch_addresses",
                    "score_coupled_images",
                    "repair_rectangular_panels",
                )
            ),
            "modules": {
                k: digest(Path("sewable", k + ".py"))
                for k in (
                    "core/geometry",
                    "core/pattern",
                    "check/seamline",
                    "solver/solve",
                )
            },
        },
    )
    h = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "reproject_free_drawings")[1]
    files = {}
    for i in range(113, 121 if first else 501):
        name = f"case_{i:03d}.json"
        raw = checked(draw, df, i)
        proj = checked(head / "project", pf, i)
        mix = checked(head / "mix", mf, i)
        if (
            proj["input"] != mf[name]
            or mix["old"] != df[name]
            or raw["design"] != data["cases"][i - 1]["design_id"]
        ):
            raise ValueError("Input drift")
        obj = {
            "source": h,
            "rank": i,
            "input": pf[name],
            "raw": df[name],
            "drawings": {
                a: solve(
                    text[a][i - 1],
                    a,
                    source_item(raw["drawings"][a], proj["drawings"][a]),
                )
                for a in ARMS
            },
        }
        if pilot and i <= 120 and checked(out, pilot, i) != obj:
            raise ValueError("Pilot drift")
        record_json(out / name, obj)
        files[name] = digest(out / name)
        if i % 25 == 0:
            print(i, flush=True)
    finish(out, "first" if first else "all", files)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("validation", "draw", "head"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
