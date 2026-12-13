"""Factor prediction conflicts at supplied addresses on source and decoded outlines."""

import argparse
import json
from pathlib import Path

from anonymous_pattern import supervision
from audit_direct_feasibility import solve
from audit_gather_conflicts import merge
from audit_stitch_novelty import records
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import family, finish
from draw_port_stream import checked
from minimum_seam_radius import individual
from predict_stitch_program import digest, record_json
from replay_declared_receiver import compareops
from score_stitch_program import parse_output
from seam_fragments import signature
from stitch_topology import structure

from sewable.gen.stitch_program import compact, expand
from sewable.gen.train import target_of

BITS = {"amount": 1, "role": 2, "ease": 4}
NAMES = (
    "predicted",
    "amount",
    "role",
    "amount_role",
    "ease",
    "amount_ease",
    "role_ease",
    "declared",
)
ARMS = (*NAMES, "modal")


def kind(t, q):
    if pair(*t[1:3]) != pair(*q[1:3]):
        raise ValueError("Different addresses")
    if t[0] == q[0] == "gather" and tuple(t[1]) == tuple(q[1]):
        return "amount"
    if "gather" in (t[0], q[0]):
        return "role"
    return "ease"


def aligned(truth, pred):
    index = {pair(*q[1:3]): q for q in pred}
    keys = [pair(*t[1:3]) for t in truth]
    if (
        len(index) != len(pred)
        or len(set(keys)) != len(keys)
        or set(keys) != set(index)
    ):
        raise ValueError("Addresses not one-to-one")
    return [index[k] for k in keys]


def policies(truth, pred):
    pairs = list(zip(truth, aligned(truth, pred), strict=True))
    out = {
        m: [t if mask & BITS[kind(t, q)] else q for t, q in pairs]
        for mask, m in enumerate(NAMES)
    }
    out["modal"] = [[*q[:3], 1.1] if kind(t, q) == "amount" else q for t, q in pairs]
    return out


def jointly_possible(first, second, ops):
    # x and y are lengths in canonical pair order. Eliminate y by comparing
    # every affine lower bound with every upper bound, including its box.
    lo, hi = first
    lower = [(0.0, second[0])]
    upper = [(0.0, second[1])]
    key = pair(*ops[0][1:3])
    for op in ops:
        if pair(*op[1:3]) != key:
            raise ValueError("Mixed seams")
        if op[0] == "seam_equal":
            a = b = 1.0
        elif op[0] == "ease":
            a, b = 1 / (1 + op[3]), 1.0
        elif op[0] == "gather":
            a = b = 1 / op[3]
        else:
            raise ValueError("Unknown instruction")
        eps = 3.00001
        if tuple(op[1]) == key[0]:
            lower.append((a, -eps))
            upper.append((b, eps))
        else:
            lower.append((1 / b, -eps / b))
            upper.append((1 / a, eps / a))
    for u, v in lower:
        for w, z in upper:
            if u > w:
                hi = min(hi, (z - v) / (u - w))
            elif u < w:
                lo = max(lo, (z - v) / (u - w))
            elif v > z:
                return False
    return bool(lo <= hi + 1e-8)


def geometry(p, truth, plans, expected, baseline=None):
    cache = {}
    marks = {}
    boxes = [
        tuple(individual(p.edge(k), 10.00001)[1] for k in pair(*t[1:3])) for t in truth
    ]
    needed = {k: [] for k in BITS}
    alone = []
    for i, (t, q, box) in enumerate(zip(truth, plans["predicted"], boxes, strict=True)):
        if not jointly_possible(*box, [t]):
            alone.append(i)
        elif not jointly_possible(*box, [t, q]):
            needed[kind(t, q)].append(i)
    for name in ("declared", *ARMS[:-2], "modal"):
        extra = [
            q for t, q in zip(truth, plans[name], strict=True) if not compareops(t, q)
        ]
        key = compact(extra)
        if key not in cache:
            cache[key] = (
                int(solve(p, merge(truth, extra))[0]["feasible"]) if expected else 0
            )
        marks[name] = cache[key]
    if marks["declared"] != expected or (
        baseline is not None and marks["predicted"] != baseline
    ):
        raise ValueError("Archive disagreement")
    if expected and alone:
        raise ValueError("Reference passed an impossible seam")
    for i, m in enumerate(NAMES):
        for k, b in BITS.items():
            if marks[m] > marks[NAMES[i | b]] or (marks[m] and not i & b and needed[k]):
                raise ValueError("Inconsistent constraint subset")
    return {"marks": marks, "needed": needed, "alone": alone}


def diagnose(obj, row, stats):
    g, _, _, _, _, order, codes = supervision(obj)
    truth = expand(g, [codes[j] for j in order])
    raw = row["entry"]["drawing"]["geometry"]
    if (
        structure(raw) != structure(g)
        or family(truth) != row["population"]
        or not stats["valid"]
    ):
        raise ValueError("Different structure or family")
    pred = expand(raw, row["entry"]["rules"]["independent"])
    plans = policies(truth, pred)
    src, draw = [parse_output(compact(x), "geometry")[0] for x in (g, raw)]
    tags = [
        kind(t, q) if not compareops(t, q) else "same"
        for t, q in zip(truth, plans["predicted"], strict=True)
    ]
    return {
        "tags": tags,
        "source": geometry(src, truth, plans, stats["source_feasible"]),
        "drawn": geometry(draw, truth, plans, stats["address"], stats["joint"]),
    }


def summary(rows):
    scores = []
    conflicts = []
    for tag, h in (
        ("other", [r for r in rows if r["population"] == "other"]),
        ("remaining", [r for r in rows if r["population"] != "other"]),
    ):
        if not h:
            continue
        for side in ("source", "drawn"):
            group = [r[side] for r in h]
            valid = [r for r in group if r["marks"]["declared"]]
            base = {
                "support": "unseen",
                "n": len(rows),
                "subset": tag,
                "cases": len(h),
                "scope": side,
                "eligible": len(valid),
            }
            for m in ARMS:
                delta = [r["marks"][m] - r["marks"]["predicted"] for r in group]
                scores.append(
                    {
                        **base,
                        "method": m,
                        "joint": sum(r["marks"][m] for r in group),
                        "gain": delta.count(1),
                        "loss": delta.count(-1),
                        "tie": delta.count(0),
                    }
                )
            for k, b in BITS.items():
                conflicts.append(
                    {
                        **base,
                        "metric": k,
                        "different": sum(r["tags"].count(k) for r in h),
                        "affected": sum(k in r["tags"] for r in h),
                        "necessary": sum(1 - r["marks"][NAMES[7 ^ b]] for r in valid),
                        "isolated_cases": sum(bool(r["needed"][k]) for r in valid),
                        "isolated_seams": sum(len(r["needed"][k]) for r in valid),
                    }
                )
    return {"summary.csv": scores, "conflicts.csv": conflicts}


def run(paired, replay, audit, out, first):
    part = "first" if first else "all"
    n = 8 if first else 111
    meta, files = inputs(replay, part, "replay_unseen_actions")
    check, af = inputs(audit, part, "audit_action_addresses")
    src = paired / "program.val.jsonl"
    names = {k for k in files if k.endswith(".json")}
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta["program"] != digest(src)
        or check["input"] != digest(replay / "protocol.json")
        or len(names) != n
        or names != {k for k in af if k.endswith(".json")}
    ):
        raise ValueError("Wrong split")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **check["helpers"],
                **signature(
                    (
                        "audit_action_addresses",
                        "minimum_seam_radius",
                        "free_boundary_lengths",
                        "replay_declared_receiver",
                        "audit_gather_conflicts",
                    )
                ),
            },
            "parents": [digest(d / "protocol.json") for d in (replay, audit)],
            "program": digest(src),
            "budget": 10,
            "tolerance": 3,
            "privileged": "known actions, addresses, source outlines and instructions",
        },
    )
    stamp = digest(out / "protocol.json")
    record_json(
        out / ("input_" + part + ".json"),
        {
            "source": stamp,
            "parents": [digest(d / part / "done.json") for d in (replay, audit)],
        },
    )
    rows = []
    dst = {}
    for i, item in enumerate(records(src), 1):
        f = out / f"case_{i:03d}.json"
        if f.name not in names:
            continue
        row = checked(replay, files, i)
        old = checked(audit, af, i)
        if (
            item["split"] != "val"
            or old["input"] != files[f.name]
            or old["population"] != row["population"]
        ):
            raise ValueError("Wrong source")
        data = diagnose(json.loads(target_of(item)), row, old["stats"])
        record = {
            "rank": i,
            "source": stamp,
            "input": files[f.name],
            "audit": af[f.name],
            "population": row["population"],
            "geometry": data,
        }
        record_json(f, record)
        dst[f.name] = digest(f)
        rows.append({"population": record["population"], **record["geometry"]})
        if len(rows) % 20 == 0:
            print(len(rows), flush=True)
    if len(rows) != n or (
        not first and sum(r["population"] == "other" for r in rows) != 93
    ):
        raise ValueError("Missing case")
    finish(out, part, dst, summary(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "replay", "audit", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
