"""Predict amounts with a receiver residual kernel on generated drawings."""

import argparse
import json
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from diagnose_cycle_arcs import ratio
from draw_port_stream import checked
from fit_contour_amounts import addresses, load_fit
from ordered_drawings import relative
from paired_program_peers import DEVELOPMENT, archive
from predict_cycle_options import CROSS, READERS, key_for
from predict_stitch_program import digest
from project_contour_amounts import FIT
from project_stitch_addresses import answers
from score_stitch_program import parse_output
from seam_fragments import signature
from stitch_topology import structure

PLAN = Path("docs/cycle-residuals.md")
MODES = ("contour", "direct", "tail", "wide", "gaussian", "flat")


def predict(pool, values, d, r):
    base = -0.5 * (
        ((pool.d - d) / (10 + 0.03 * d)) ** 2 + ((pool.r - r) / (10 + 0.03 * r)) ** 2
    )
    residual = d / values - r
    tail = -np.log1p((residual / 3) ** 2)

    def best(log):
        return pool.best(np.exp(log - log.max()))

    raw = best(base)
    return [
        raw,
        ratio(pool, d, r, raw),
        best(base + tail),
        best(base - np.log1p((residual / 10) ** 2)),
        best(base - 0.5 * (residual / 3) ** 2),
        best(tail),
    ]


def suggest(bank, text, commands, cache):
    obj = json.loads(text)
    pattern = parse_output(text, "geometry")[0]
    data = structure(obj)
    seq = relative(data, commands)
    res = []
    for (a, b, _), spec, op in zip(data[1], addresses(obj), seq, strict=True):
        if op == 0:
            res.append(0)
            continue
        kind, side, v = op
        d, r = [pattern.edge(u).length() for u in ((b, a) if side else (a, b))]
        key = key_for(bank, spec, kind, side)
        group, (_, value) = bank.select(spec, kind, side, d, r)
        if kind == "gather":
            if key not in cache:
                cache[key] = np.array([t for t, _, _ in bank.groups[key]])
            menu = predict(bank.cache[key], cache[key], d, r)
        else:
            menu = [value] * len(MODES)
        if key[0] != group or menu[0] != value or value != v:
            raise ValueError("Changed base amount")
        res.append([kind, side, menu])
    return res


def run(val, amounts, root, first):
    cases, texts, seal = answers(val.parent / "paired", val, False)
    src = root / "cycle_amounts"
    if (
        seal != DEVELOPMENT
        or digest(src / "all/done.json") != CROSS
        or digest(amounts / "fit/all/done.json") != FIT
    ):
        raise ValueError("Unexpected inputs")
    _, idx = inputs(src, "all", "predict_cycle_amounts")
    bank = load_fit(amounts)
    cache = {}
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "plan": digest(PLAN),
        "pred": CROSS,
        "bank": FIT,
        "val": seal,
        "helpers": signature(
            (
                "predict_cycle_amounts",
                "predict_cycle_options",
                "diagnose_cycle_arcs",
                "grade_cycle_options",
                "paired_program_peers",
                "fit_contour_amounts",
                "ordered_drawings",
                "score_stitch_program",
                "stitch_topology",
                "project_stitch_addresses",
                "draw_port_stream",
            )
        ),
    }

    def one(i, name):
        obj = checked(src, idx, i)["geometry"]
        return {
            "input": idx[name],
            "design": cases[i - 1]["design_id"],
            "options": None
            if obj is None
            else {
                m: suggest(bank, texts["geometry"][i - 1], obj[m]["contour"], cache)
                for m in READERS
            },
        }

    out = root / "cycle_residuals"
    rows = archive(out, stamp, first, one)
    print(
        sum(r["options"] is not None for r in rows),
        digest(out / ("first" if first else "all") / "done.json"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "amounts", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
