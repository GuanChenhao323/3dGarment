"""Keep the declared donor while changing only how the scalar is read."""

import argparse
import hashlib
from pathlib import Path

from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from fit_contour_amounts import PLAN as PROTOCOL
from fit_contour_amounts import addresses, load_fit
from paired_program_peers import (
    DEVELOPMENT,
    DRAW,
    PLAN,
    archive,
    cohort,
    collect,
    locked,
    operations,
    parse_output,
    prepare,
    solve,
)
from predict_stitch_program import digest
from seam_fragments import signature

from sewable.gen.stitch_program import compact

FIT = "c275a5996212a77246739c23adc4c535c182f13da1d2f90f506b15be774b0150"
ROLES = ("procedure", "emitted")
READERS = ("frequency", "contour")
ARMS = tuple(a + "_" + b for a in ROLES for b in READERS)


def choose(p, obj, ops, bank):
    lookup = {
        pair(u, v): (tuple(u), spec)
        for (u, v, _), spec in zip(obj["stitches"], addresses(obj), strict=True)
    }
    if len(lookup) != len(ops):
        raise ValueError("Repeated link")
    decisions = {k: [] for k in READERS}
    used = [0] * 4
    for op in ops:
        kind, a, b = op[:3]
        start, spec = lookup.pop(pair(a, b))
        if kind == "seam_equal":
            for values in decisions.values():
                values.append(op)
            continue
        lengths = [p.edge(tuple(endpoint)).length() for endpoint in (a, b)]
        group, values = bank.select(spec, kind, int(start != tuple(a)), *lengths)
        used[group] += 1
        for k, v in zip(READERS, values, strict=True):
            decisions[k].append([kind, a, b, v])
    if lookup:
        raise ValueError("Incomplete selection")
    return decisions, used


def project(text, item, draft, bank):
    if draft is None:
        return {"key": None, "owners": {}, "solutions": {}, "backoff": {}}
    obj, key, _ = draft
    p = parse_output(text, "program")[0]
    known = {compact(operations(item, k)): k for k in ("equal", *ROLES)}
    owners = {}
    solutions = {}
    backoff = {}
    for role in ROLES:
        ops = operations(item, role)
        choices, backoff[role] = choose(p, obj, ops, bank)
        for k, values in choices.items():
            if [x[:3] for x in values] != [x[:3] for x in ops]:
                raise ValueError("Changed donor or address")
            code = compact(values)
            if code not in known:
                name = f"new_{len(solutions)}"
                known[code] = name
                solutions[name] = solve(p, values)
            owners[role + "_" + k] = known[code]
    return {
        "key": hashlib.sha256(key.encode()).hexdigest(),
        "owners": owners,
        "solutions": solutions,
        "backoff": backoff,
    }


def run(validation, draw, out, first):
    seal = locked(validation / "graded.json", DEVELOPMENT)
    plan = locked(validation / "plan.json", PLAN)
    data = locked(validation / "inputs.json", plan["inputs"])
    cohort(data, "val", 500)
    proof = locked(validation / "grade/protocol.json", seal["protocol"])
    spec, texts = collect(validation, "program", data)
    if (
        spec != proof["program"]
        or hashlib.sha256(compact(texts).encode()).hexdigest() != proof["texts"][1]
        or digest(draw / "all/done.json") != DRAW
    ):
        raise ValueError("Different predictions")
    _, idx = inputs(draw, "all", "project_stitch_addresses")
    if digest(out / "fit/all/done.json") != FIT:
        raise ValueError("Different estimator")
    bank = load_fit(out)
    drafts, _ = prepare(data["cases"], texts, draw, idx)
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "validation": DEVELOPMENT,
        "bank": FIT,
        "draw": DRAW,
        "plan": digest(PROTOCOL),
        "helpers": signature(
            (
                "paired_endpoint",
                "paired_program_peers",
                "fit_contour_amounts",
                "fit_stitch_address_table",
                "project_stitch_addresses",
                "trace_paired_policy_disagreement",
                "solve_local_seam_graph",
                "score_stitch_program",
                "predict_stitch_program",
                "compare_visible_repairs",
                "score_coupled_images",
                "direct_gather_mode",
            )
        ),
        "codec": digest(Path("sewable/gen/stitch_program.py")),
    }

    def evaluate(i, name):
        d = checked(draw, idx, i)
        return {
            "input": idx[name],
            **project(texts[i - 1], d["drawings"]["program"], drafts[i], bank),
        }

    rows = archive(out / "plans", stamp, first, evaluate)
    print(
        "valid, new solves",
        sum(bool(r["owners"]) for r in rows),
        sum(len(r["solutions"]) for r in rows),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("validation", "draw", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
