"""Blind fallback from predicted endpoint solutions to a common chord construction."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from break_redraft_ties import PICKS, decide
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_external_8b import drawings
from paired_program_peers import DRAW, archive
from predict_stitch_program import digest
from score_coupled_images import displacement
from seam_fragments import signature
from select_by_draft import predictions
from select_paired_redraft import CANDIDATES, candidate
from solve_chord_cones import intervals, scaffold, solve
from solve_local_seam_graph import residual, solve_local

PLAN = Path("docs/predicted-chord-reach.md")
STEPS = ("local10", "cone10", "local20", "cone20")


def route(old, second=None, cone=None):
    result = {k: "base" for k in STEPS}
    if not old["accepted"] and old["usable"]:
        if second is not None and second["accepted"]:
            result["local20"] = result["cone20"] = "second"
        if cone is not None and cone["accepted"]:
            if cone["peak"] <= 10.0000001:
                result["cone10"] = "cone"
            if result["local20"] == "base":
                result["cone20"] = "cone"
    return result


def record(p, q, ops, item, m):
    d = displacement(p, q)
    if not d <= 20.0000001:
        raise ValueError("Cap exceeded")
    own = bool(ops) and all(residual(q, x) <= 3 for x in ops)
    if own:
        state = candidate(("scored", q, round(d * 1000)), item, m)
    else:
        state = {"accepted": False}
    if state["accepted"]:
        state["vertices"] = {k: v.vertices.tolist() for k, v in q.panels.items()}
    return {**state, "peak": d, "own": own}


def changed(p, q, item, m):
    v = item["variants"][m]
    if "owner" in v:
        v = item["variants"][v["owner"]]
    ops = v["operations"]
    try:
        alt = solve_local(q, ops)
        if displacement(q, alt) > 10.0000001:
            raise ValueError("Path exceeded")
        second = record(p, alt, ops, item, m)
    except (RuntimeError, ArithmeticError, np.linalg.LinAlgError) as exc:
        second = {"accepted": False, "failure": str(exc)}
    cone = {"accepted": False}
    try:
        if intervals(scaffold(p)[1], ops, 20):
            status = "excluded"
        else:
            trial, status, _, path = solve(p, ops, 20)
            cone["path"] = path
            if trial is not None:
                cone.update(record(p, trial, ops, item, m))
    except ValueError as exc:
        if str(exc) != "Zero chord":
            raise
        status = "zero"
    return {"second": second, "cone": {**cone, "solver": status}}


def one(task):
    i, draw, pick, df, pf, texts, design = task
    name = f"case_{i:03d}.json"
    d = checked(draw, {name: df}, i)
    prior = checked(pick, {name: pf}, i)
    if prior["input"] != df or d["design"] != design:
        raise ValueError("Drawing changed")
    old = prior["states"]
    decisions = {}
    choices = {}
    updates = {}
    for a, text in texts.items():
        item = d["drawings"][a]
        variants = drawings(text, a, item)
        memo = {}
        for k, (arm, m) in CANDIDATES.items():
            if arm != a:
                continue
            state, q, motion = variants[m]
            base = old[k]
            if state != base["status"] or motion != base.get("motion", 0):
                raise ValueError("Archived candidate differs")
            update = {}
            if base["usable"] and not base["accepted"]:
                v = item["variants"][m]
                owner = v.get("owner", m)
                if owner not in memo:
                    memo[owner] = changed(variants["raw"][1], q, item, m)
                update = memo[owner]
            updates[k] = update
            decisions[k] = route(base, **update)
    for stage in STEPS:
        states = {k: updates[k].get(decisions[k][stage], old[k]) for k in CANDIDATES}
        result = decide(states)["choices"]
        choices[stage] = {
            **{k: k for k in CANDIDATES},
            "native": result["native_min"],
            "lookup": result["lookup_min"],
        }
    return {
        "input": [df, pf],
        "base": old,
        "updates": updates,
        "routes": decisions,
        "choices": choices,
    }


def run(val, draw, root, first):
    data, texts = predictions(val)
    pick = root / "redraft_select"
    if (
        digest(pick / "all/done.json") != PICKS
        or digest(draw / "all/done.json") != DRAW
    ):
        raise ValueError("Invalid source")
    meta, pf = inputs(pick, "all", "select_paired_redraft")
    _, df = inputs(draw, "all", "project_stitch_addresses")
    if any(digest(Path("sewable/check") / k) != v for k, v in meta["checks"].items()):
        raise ValueError("Changed acceptance")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "draw": DRAW,
        "picks": PICKS,
        "plan": digest(PLAN),
        "checks": meta["checks"],
        "helpers": {
            **meta["helpers"],
            **signature(
                (
                    "solve_chord_cones",
                    "select_paired_redraft",
                    "close_program_balance",
                    "bound_free_seams",
                    "select_by_draft",
                    "break_redraft_ties",
                    "repair_rectangular_panels",
                )
            ),
        },
    }
    tasks = []
    for i in range(1, 9 if first else 501):
        name = f"case_{i:03d}.json"
        tasks.append(
            (
                i,
                draw,
                pick,
                df[name],
                pf[name],
                {a: t[i - 1] for a, t in texts.items()},
                data["cases"][i - 1]["design_id"],
            )
        )
    with ProcessPoolExecutor(max_workers=2) as pool:
        stream = pool.map(one, tasks)

        def evaluate(i, name):
            r = next(stream)
            if r["input"] != [df[name], pf[name]]:
                raise ValueError("Changed row order")
            return r

        rows = archive(root / "chord_proposals", stamp, first, evaluate)
    print(
        "returned cones",
        {
            k: sum(v[k] == "cone" for r in rows for v in r["routes"].values())
            for k in STEPS
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "draw", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
