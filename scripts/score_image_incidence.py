"""Independently compare predicted sewing graphs with frozen validation structures."""

import argparse
import json
from itertools import islice
from pathlib import Path

import numpy as np
from audit_stitch_novelty import index, records
from decode_image_incidence import MODES
from fit_image_incidence import factors
from predict_stitch_program import digest, read, record_json
from stitch_topology import structure
from summarize_visual_mates import interval, write

from sewable.gen.train import target_of

LEVELS = ("panels", "runs", "exact")
KEYS = (
    "valid",
    "search_failed",
    "unpaired",
    "dangling",
    "supported",
    "novel",
    "roster",
    "pred",
    "target",
    "tp",
    *LEVELS,
)


def structure_of(g):
    return g["sizes"], [(tuple(a), tuple(b), f) for a, b, f in g["stitches"]]


def edges(data):
    return {(*sorted((a, b)), f) for a, b, f in data[1]}


def grade(lut, gt, graph, vocab):
    target = structure(gt)
    truth = lut.keys(target)
    unseen = 1 - lut.seen(truth)[-1]
    if graph["status"] not in ("ok", "empty", "search_failed"):
        raise ValueError("Bad status")
    failed = graph["status"] == "search_failed"
    valid = graph["status"] == "ok"
    result = {k: 0 for k in KEYS}
    result.update(
        valid=int(valid),
        search_failed=int(failed),
        target=len(target[1]),
        supported=int(set(factors(gt)) <= vocab),
        unpaired=graph.get("unpaired", 0),
        dangling=int(graph.get("unpaired", 0) > 0),
    )
    if valid:
        pred = structure_of(graph)
        generated = lut.keys(pred)
        result.update(
            novel=1 - lut.seen(generated)[-1],
            roster=int(target[0] == pred[0]),
            pred=len(pred[1]),
            tp=len(edges(pred) & edges(target)),
        )
        result.update(
            {
                name: int(a == b)
                for name, a, b in zip(LEVELS, truth, generated, strict=True)
            }
        )
        if not result["exact"] <= result["runs"] <= result["panels"]:
            raise ValueError("Inconsistent nesting")
    return {"unseen": unseen, **result}


def tables(rows):
    totals = []
    comparisons = []
    for support in ("total", "seen", "unseen"):
        selected = [
            r
            for r in rows
            if support == "total" or r["unseen"] == int(support == "unseen")
        ]
        if not selected:
            continue
        ranks = [r["rank"] for r in selected if r["method"] == "joint"]
        tab = {(r["rank"], r["method"]): r for r in selected}
        if len(tab) != len(selected) or set(tab) != {
            (i, m) for i in ranks for m in MODES
        }:
            raise ValueError("Unpaired scores")
        for m in MODES:
            totals.append(
                {
                    "support": support,
                    "method": m,
                    "n": len(ranks),
                    **{k: sum(tab[i, m][k] for i in ranks) for k in KEYS},
                }
            )
        cols = [(m, k) for m in ("retrieve", "sequential") for k in (*LEVELS, "roster")]
        diff = np.array(
            [[tab[i, "joint"][k] - tab[i, m][k] for m, k in cols] for i in ranks]
        )
        for (m, k), d, (avg, lo, hi) in zip(cols, diff.T, interval(diff), strict=True):
            comparisons.append(
                {
                    "support": support,
                    "baseline": m,
                    "metric": k,
                    "n": len(ranks),
                    "gain": int((d > 0).sum()),
                    "loss": int((d < 0).sum()),
                    "delta_ppm": avg,
                    "lo_ppm": lo,
                    "hi_ppm": hi,
                }
            )
    return totals, comparisons


def run(paired, fit, graphs, out, pilot):
    config = read(paired / "paired.json")
    meta = read(fit / "protocol.json")
    info = read(graphs / "protocol.json")
    if (
        meta["pilot"] != pilot
        or info["pilot"] != pilot
        or meta["paired"] != digest(paired / "paired.json")
        or info["fit"] != digest(fit / "protocol.json")
        or info["graphs"] != digest(graphs / "graphs.json")
        or any(
            config[s]["geometry"]["sha256"] != digest(paired / f"geometry.{s}.jsonl")
            for s in ("train", "val")
        )
    ):
        raise ValueError("Unfrozen scoring input")
    vocab = set(map(tuple, meta["vocabulary"]))
    predicted = read(graphs / "graphs.json")
    n = 32 if pilot else 500
    if [r["rank"] for r in predicted] != list(range(1, n + 1)):
        raise ValueError("Cohort changed")
    lut, used = index(paired / "geometry.train.jsonl", 128 if pilot else 10000)
    results = []
    for r, plan in zip(
        islice(records(paired / "geometry.val.jsonl"), n), predicted, strict=True
    ):
        if r["split"] != "val" or r["design_id"] in used:
            raise ValueError("Design overlap")
        used.add(r["design_id"])
        gt = json.loads(target_of(r))
        for m in MODES:
            item = grade(lut, gt, plan[m], vocab)
            if (m == "retrieve" and (item["novel"] or not item["valid"])) or (
                m != "sequential" and item["unpaired"]
            ):
                raise ValueError("Decoder violated its support")
            results.append({"rank": plan["rank"], "method": m, **item})
    totals, comp = tables(results)
    if not pilot and {r["support"]: r["n"] for r in totals} != {
        "total": 500,
        "seen": 389,
        "unseen": 111,
    }:
        raise ValueError("Changed inventory")
    out.mkdir(exist_ok=False, parents=True)
    write(out / "rows.csv", results)
    write(out / "summary.csv", totals)
    write(out / "contrasts.csv", comp)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "plans": digest(graphs / "protocol.json"),
            "rows": digest(out / "rows.csv"),
            "seed": 1212,
            "draws": 10000,
        },
    )
    print("complete", len(results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "fit", "graphs", "out"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--pilot", action="store_true")
    run(**vars(parser.parse_args()))
