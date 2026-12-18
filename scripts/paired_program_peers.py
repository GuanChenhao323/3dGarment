"""Blind exchanges of whole emitted programs on the same named stitch graph."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from bound_paired_assignments import DRAW
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from paired_endpoint import DEVELOPMENT, PLAN, cohort, locked
from predict_stitch_program import collect, digest, record_json
from score_coupled_images import displacement
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import solve_local
from trace_paired_policy_disagreement import operations

from sewable.gen.stitch_program import compact, expand, pack

PROTOCOL = Path("docs/paired-program-peers.md")


def graph(g):
    sizes = sorted((p["name"], len(p["edges"])) for p in g["panels"])
    return compact([sizes, sorted((pair(a, b), f) for a, b, f in g["stitches"])])


def canonical(ops):
    rows = []
    for op in ops:
        a, b = pair(*op[1:3])
        rows.append(
            (
                a,
                b,
                op[0],
                None if op[0] == "seam_equal" else (tuple(op[1]), float(op[3])),
            )
        )
    return compact(sorted(rows))


def rebind(g, ops):
    codes = pack(g, ops)
    new = sorted(expand(g, codes), key=lambda op: pair(*op[1:3]))
    if canonical(new) != canonical(ops):
        raise ValueError("Changed physical donor")
    return new


def prepare(cases, texts, draw, index):
    groups = defaultdict(list)
    defaults = {}
    drafts = {}
    for c, text in zip(cases, texts, strict=True):
        i = c["rank"]
        d = checked(draw, index, i)
        if d["design"] != c["design_id"]:
            raise ValueError("Different drawing")
        item = d["drawings"]["program"]
        if "invalid" in item:
            drafts[i] = None
            continue
        obj = json.loads(text)
        codes = obj.pop("relations")
        key = graph(obj)
        proc = canonical(operations(item, "procedure"))
        if defaults.setdefault(key, proc) != proc:
            raise ValueError("Lookup not constant")
        raw = operations(item, "emitted")
        if rebind(obj, raw) != raw or expand(obj, codes) != expand(obj, pack(obj, raw)):
            raise ValueError("Emission mismatch")
        drafts[i] = (obj, key, raw)
        groups[key].append(i)
    return drafts, groups


def solve(p, ops):
    try:
        q = solve_local(p, ops) if ops else p
    except (ArithmeticError, ValueError, np.linalg.LinAlgError) as exc:
        return {"status": "solver_failed", "operations": ops, "reason": str(exc)}
    move = displacement(p, q)
    if move > 10.00001:
        raise ValueError("Over budget")
    return {
        "status": "ok",
        "operations": ops,
        "motion": move,
        "vertices": {k: v.vertices.tolist() for k, v in q.panels.items()},
    }


def project(i, text, item, drafts, groups):
    if drafts[i] is None:
        return {"key": None, "owners": {}, "solutions": {}}
    obj, key, raw = drafts[i]
    variants = item["variants"]
    known = {compact(operations(item, k)): k for k in ("equal", "procedure", "emitted")}
    owners = {}
    solutions = {}
    p = None
    if i <= 8:
        p = parse_output(text, "program")[0]
        old = variants["emitted"]
        if "owner" in old:
            old = variants[old["owner"]]
        if solve(p, raw) != old:
            raise ValueError("Failed pilot replay")
    for j in groups[key]:
        if j == i:
            continue
        ops = rebind(obj, drafts[j][2])
        code = compact(ops)
        if code not in known:
            if p is None:
                p = parse_output(text, "program")[0]
            name = f"new_{len(solutions)}"
            known[code] = name
            solutions[name] = solve(p, ops)
        owners[str(j)] = known[code]
    return {
        "key": hashlib.sha256(key.encode()).hexdigest(),
        "owners": owners,
        "solutions": solutions,
    }


def archive(out, stamp, first, evaluate, tabulate=None):
    if not out.resolve().is_relative_to((Path.home() / "sim_outputs").resolve()):
        raise ValueError("Private directory required")
    out.mkdir(parents=True, exist_ok=True)
    record_json(out / "protocol.json", stamp)
    h = digest(out / "protocol.json")
    prev = None if first else inputs(out, "first", Path(stamp["code_name"]).stem)[1]
    rows = []
    files = {}
    for i in range(1, 9 if first else 501):
        name = f"case_{i:03d}.json"
        row = json.loads(compact({"rank": i, "source": h, **evaluate(i, name)}))
        if prev and i <= 8 and row != checked(out, prev, i):
            raise ValueError("Pilot drift")
        record_json(out / name, row)
        files[name] = digest(out / name)
        rows.append(row)
        if i % 100 == 0 or first:
            print("processed", i, flush=True)
    finish(
        out,
        "first" if first else "all",
        files,
        tabulate(rows) if tabulate and not first else {},
    )
    return rows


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
    drafts, groups = prepare(data["cases"], texts, draw, idx)
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "validation": DEVELOPMENT,
        "draw": DRAW,
        "plan": digest(PROTOCOL),
        "helpers": signature(
            (
                "paired_endpoint",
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
            **project(i, texts[i - 1], d["drawings"]["program"], drafts, groups),
        }

    rows = archive(out, stamp, first, evaluate)
    print(
        "support, pairs, changed, new solves",
        sum(bool(r["owners"]) for r in rows),
        sum(len(r["owners"]) for r in rows),
        sum(any(v != "emitted" for v in r["owners"].values()) for r in rows),
        sum(len(r["solutions"]) for r in rows),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("validation", "draw", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
