"""Predict continuous amounts from empirical training mass and generated motion limits."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from check_program_number_fit import FIT
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from fit_program_numbers import addresses, load
from grade_program_numbers import NUM
from paired_program_peers import DEVELOPMENT, archive, locked
from predict_stitch_program import digest
from project_stitch_addresses import answers
from score_stitch_program import parse_output
from seam_fragments import signature
from seam_reach import length_interval
from seam_reach import locked as pins
from solve_local_seam_graph import vertices

PLAN = Path("docs/reachable-amount-decoder.md")
METHODS = ("emitted", "prior", "reach", "shift")


def attainable(kind, amounts, bands):
    (d, D), (r, R) = bands
    if kind == "gather":
        return (d / amounts - R <= 3.000001) & (r - D / amounts <= 3.000001)
    if kind != "ease":
        raise ValueError("Missing directed operation")
    return (d / (1 + amounts) - R <= 3.000001) & (r - D <= 3.000001)


def overlap(kind, raw, length, values, weights):
    if not len(values) or length <= 1e-6:
        return raw
    width = (values + int(kind == "ease")) * (3 / length)
    lo = np.maximum(1.1 if kind == "gather" else 0, values - width)
    hi = np.minimum(np.inf if kind == "gather" else 0.5, values + width)
    if np.any(hi < lo) or np.any(weights <= 0):
        raise ValueError("Invalid training distribution")
    # Add starts before removing ends, so a tie at a closed boundary counts twice.
    x, inv = np.unique(np.concatenate([lo, hi]), return_inverse=True)
    a, b = np.split(inv, 2)
    start = np.bincount(a, weights, minlength=len(x))
    end = np.bincount(b, weights, minlength=len(x))
    right = np.cumsum(start - end)
    at = right + end
    best = at.max()
    if weights[(lo <= raw) & (raw <= hi)].sum() == best:
        return raw
    span = right[:-1] == best
    isolated = (at == best) & ~np.r_[span, False] & ~np.r_[False, span]
    points = np.r_[x[isolated], (x[:-1][span] + x[1:][span]) / 2]
    value = float(min(points, key=lambda v: (abs(v - raw), v)))
    if weights[(lo <= value) & (value <= hi)].sum() != best:
        raise ValueError("Not optimal")
    return value


def query(p, op, pinned):
    def band(ref):
        radii = [0.0 if k in pinned else 10.0 for k in vertices(p, ref)]
        return length_interval(p.edge(tuple(ref)), *radii)

    return [band(ref) for ref in op[1:3]], p.edge(tuple(op[2])).length()


def collect(cases, texts, base, idx):
    import json

    rows = {}
    bins = defaultdict(list)
    for case, text in zip(cases, texts, strict=True):
        i = case["rank"]
        inputs_ = checked(base, idx, i)["options"]
        row = {}
        if inputs_:
            p, ops, _ = parse_output(text, "program")
            frozen = pins(p)
            obj = json.loads(text)
            for k, v, keys in addresses(obj, ops):
                op = inputs_[k]["op"]
                if op[3] != v:
                    raise ValueError("Changed number")
                bands, length = query(p, op, frozen)
                bins[keys["exact"]].append((i, k))
                row[k] = (keys, bands, length, op)
        rows[i] = row
    shift = {}
    for group in bins.values():
        if len({i for i, k in group}) != len(group):
            raise ValueError("Repeated exact key")
        shift.update(zip(group, group[1:] + group[:1], strict=True))
    return rows, shift


def predict(item, other, table, source):
    keys, bands, length, op = item
    kind = op[0]
    if other[0]["exact"] != keys["exact"]:
        raise ValueError("Incompatible shift")
    for level in ("exact", "named", "kind"):
        fit = table.get(keys[level])
        if fit is not None and fit[1].sum() >= 10:
            break
    if fit is None or fit[1].sum() < 10:
        raise ValueError("Insufficient type support")
    values, weights = fit
    raw = op[3]
    result = {"emitted": raw}
    empty = []
    for k, b in (("prior", None), ("reach", bands), ("shift", other[1])):
        active = (
            attainable(kind, values, b) if b is not None else np.ones(len(values), bool)
        )
        if not active.any():
            empty.append(k)
        result[k] = overlap(kind, raw, length, values[active], weights[active])
    return {
        "values": result,
        "empty": empty,
        "level": level,
        "other": source,
        "bands": bands,
        "length": length,
    }


def run(val, root, first):
    locked(val / "graded.json", DEVELOPMENT)
    base = root / "numbers"
    meta, idx = inputs(base, "all", "program_number_sources")
    if (
        digest(base / "all/done.json") != NUM
        or digest(root / "number_fit/all/done.json") != FIT
    ):
        raise ValueError("Changed inventory")
    data = val.parent / "paired"
    table = {k: np.array(v, dtype=float).T for k, v in load(data, root).items()}
    cases, texts, _ = answers(data, val, False)
    rows, shift = collect(cases, texts["program"], base, idx)
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "numbers": NUM,
        "fit": FIT,
        "plan": digest(PLAN),
        "helpers": {
            **meta["helpers"],
            **signature(
                (
                    "program_number_sources",
                    "fit_program_numbers",
                    "seam_reach",
                    "solve_local_seam_graph",
                    "check_program_number_fit",
                    "grade_program_numbers",
                )
            ),
        },
    }

    def evaluate(i, name):
        pred = {}
        for k, item in rows[i].items():
            j, u = shift[i, k]
            pred[k] = predict(item, rows[j][u], table, j)
        return {"input": idx[name], "pred": pred}

    archive(root / "number_decode", stamp, first, evaluate)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("val", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
