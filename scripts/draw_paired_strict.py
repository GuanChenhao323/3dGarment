"""Draw two autonomous generators under the same ratio policies and movement limits."""

import argparse
import json
from pathlib import Path

import numpy as np
from close_program_balance import Rejected, draw, restore
from compare_vertex_transfer import inputs
from direct_balance_controls import index
from draw_port_stream import checked
from draw_strict_sources import satisfies
from fit_edge_balance import role, scale
from grade_strict_sources import DRAWN
from paired_program_peers import DEVELOPMENT, DRAW, archive, locked, operations
from predict_edge_balance import reconstruct
from predict_stitch_program import digest
from project_stitch_addresses import ARMS, answers
from score_stitch_program import ERRORS, parse_output
from seam_fragments import signature
from select_closure_fallback import CLOSED, inspect

from sewable.gen.stitch_program import compact

PLAN = Path("docs/paired-strict-drawing.md")
LIMITS = (40, 10)
SHARED = ("equal", "length", "length_floor", "procedure", "procedure_floor")
POLICIES = {"geometry": SHARED, "program": (*SHARED, "emitted", "ease_floor")}
REPLAY = ("equal", "procedure", "emitted", "ease_floor")


def source(m):
    return "emitted" if m == "ease_floor" else m.removesuffix("_floor")


def lengths(a, b, op, floor):
    z = role(op)
    factor = 0 if floor and op[0] == "ease" else (z[1] + z[3]) / 10
    return reconstruct(scale(a, b), factor)


def contract(start, end, limit):
    delta = np.asarray(end, dtype=float) - start
    d = float(np.abs(delta).sum(axis=1).max())
    return (start + (limit / d) * delta).tolist() if d > limit else end


def restrict(p, v, limit):
    x = {k: contract(p.panels[k].vertices, a, limit) for k, a in v.items()}
    q = restore(p, x)
    d = 0.0
    for k, t in q.panels.items():
        b = p.panels[k]
        if b.area() * t.area() <= 0 or min(e.chord() for e in t.edges) < 0.1:
            raise Rejected("Winding or collapse")
        d = max(d, float(np.abs(t.vertices - b.vertices).sum(axis=1).max()))
    if d > limit + 1e-5:
        raise ValueError("Exceeded cap")
    return x, q, d


def candidates(p, arm, item, history, prior):
    methods = POLICIES[arm]
    rules = {key: operations(item, key) for key in sorted({source(m) for m in methods})}
    raw = {
        k: [p.edge(tuple(r)).length() for r in json.loads(k)]
        for k in index(rules["equal"])
    }
    if len(raw) != len(p.stitches):
        raise ValueError("Incomplete program")
    original = inspect(p, rules["equal"])
    before = {k: satisfies(p, z) for k, z in rules.items()}
    cache = {}
    shapes = {}
    choices = {}
    evaluated = {}
    for m in methods:
        ops = rules[source(m)]
        by = index(ops)
        if raw.keys() != by.keys():
            raise ValueError("Unknown seam")
        records = {
            k: {
                "lengths": {
                    "raw": ab,
                    "target": lengths(*ab, by[k], m.endswith("_floor")),
                }
            }
            for k, ab in raw.items()
        }
        key = compact([records[k]["lengths"]["target"] for k in sorted(raw)])
        replay = arm == "program" and m in REPLAY
        if replay:
            owner = history["choices"][m]["owner"]
            d = (
                prior["drawings"]["direct"]
                if owner == "emitted"
                else history["drawings"][owner]
            )
            if key in cache and d != cache[key]:
                raise ValueError("Equivalent targets changed shape")
            cache[key] = d
        elif key not in cache:
            cache[key] = draw(p, records, "target")
        d = cache[key]
        for limit in LIMITS:
            label = f"{m}_{limit}"
            result = {"shape": "raw", "before": before[source(m)], "failed": 0}
            if d["status"] != "ok":
                result.update(failed=1, reason=d["reason"])
            else:
                try:
                    if limit == 40 or d["motion"] <= 10:
                        x = d["vertices"]
                        ident = compact(x)
                        if ident not in evaluated:
                            evaluated[ident] = (restore(p, x), d["motion"], {})
                    else:
                        x, q, motion = restrict(p, d["vertices"], limit)
                        ident = compact(x)
                        evaluated.setdefault(ident, (q, motion, {}))
                    q, motion, tags = evaluated[ident]
                    valid = satisfies(q, ops)
                    result.update(after=valid, proposed=motion)
                    if valid and (original["failed"] or not result["before"]):
                        if "cut" not in tags:
                            tags["cut"] = int(bool(inspect(q, ops)["failed"]))
                        result["cut"] = tags["cut"]
                        if not tags["cut"]:
                            name = tags.setdefault("owner", label)
                            shapes[name] = {"vertices": x, "motion": motion}
                            result["shape"] = name
                except Rejected as exc:
                    result.update(failed=1, reason=str(exc))
            if (
                replay
                and limit == 40
                and int(result["shape"] != "raw") != history["choices"][m]["own"]
            ):
                raise ValueError("Decision drift")
            choices[label] = result
    return {
        "shapes": shapes,
        "choices": choices,
        "raw_cut": int(bool(original["failed"])),
        "rules": rules,
    }


def run(val, drawings, root, first):
    locked(val / "graded.json", DEVELOPMENT)
    b = root / "edge_balance"
    old = b / "strict_sources"
    c = b / "closure"
    a, df = inputs(drawings, "all", "project_stitch_addresses")
    h, hf = inputs(old, "all", "draw_strict_sources")
    _, cf = inputs(c, "all", "close_program_balance")
    if [digest(d / "all/done.json") for d in (drawings, old, c)] != [
        DRAW,
        DRAWN,
        CLOSED,
    ]:
        raise ValueError("Changed outputs")
    cases, texts, _ = answers(val.parent / "paired", val, False)
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(PLAN),
        "validation": DEVELOPMENT,
        "inputs": [DRAW, DRAWN, CLOSED],
        "helpers": {
            **a["helpers"],
            **h["helpers"],
            **signature(
                (
                    "draw_strict_sources",
                    "fit_edge_balance",
                    "predict_edge_balance",
                    "project_stitch_addresses",
                    "trace_paired_policy_disagreement",
                    "close_program_balance",
                )
            ),
        },
        "cut": h["cut"],
        "geometry": h["geometry"],
    }

    def evaluate(i, name):
        r = checked(drawings, df, i)
        if r["design"] != cases[i - 1]["design_id"]:
            raise ValueError("Wrong rank")
        out = {}
        for arm in ARMS:
            item = r["drawings"][arm]
            try:
                p, ops, err = parse_output(texts[arm][i - 1], arm)
            except ERRORS as exc:
                if item != {"invalid": str(exc)}:
                    raise ValueError("Rejection drift") from exc
                out[arm] = None
                continue
            history = prior = None
            if arm == "program":
                history = checked(old, hf, i)
                prior = checked(c, cf, i)
                if (
                    err
                    or ops != operations(item, "emitted")
                    or history["input"][0] != cf[name]
                ):
                    raise ValueError("Changed program")
            out[arm] = candidates(p, arm, item, history, prior)
        return {"input": [df[name], hf[name], cf[name]], "arms": out}

    archive(b / "paired_strict", stamp, first, evaluate)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "drawings", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
