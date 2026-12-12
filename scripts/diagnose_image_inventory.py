"""Privileged graph-only interventions. Never use these graphs to report image-only performance."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_stitch_novelty import records
from decode_image_incidence import Decoder
from fit_image_incidence import factors
from predict_stitch_program import digest, read, record_json
from scipy.optimize import LinearConstraint
from scipy.sparse import csr_matrix
from score_image_incidence import edges, structure_of
from stitch_topology import contour_key, structure
from summarize_visual_archive import rows
from summarize_visual_mates import write

from sewable.gen.train import target_of

MODES = ("joint", "names", "roster", "masks", "prior_masks")


def force(d, s, truth, mode):
    named = {x[1] for x in truth if x[0] == "name"}
    if not named <= set(d.names):
        return None
    masks = {x for x in truth if x[0] == "mask"}
    sizes = {x[1]: len(x) - 2 for x in masks}
    fixed = {j: int(x in named) for x, j in d.names.items()}
    if mode == "roster":
        for x in named:
            for j in d.masks[x]:
                if len(d.v[j]) - 2 != sizes[x]:
                    fixed[j] = 0
    elif mode in ("masks", "prior_masks"):
        if not masks <= set(d.v):
            return None
        for x in named:
            for j in d.masks[x]:
                fixed[j] = int(d.v[j] in masks)
    elif mode != "names":
        raise ValueError("Wrong intervention")
    n = len(fixed)
    matrix = csr_matrix((np.ones(n), (np.arange(n), list(fixed))), shape=(n, len(d.v)))
    values = np.array(list(fixed.values()))
    saved = d.eq
    try:
        d.eq = [saved, LinearConstraint(matrix, values, values)]
        active = d.joint(s)
    finally:
        d.eq = saved
    if active is not None:
        bits = np.zeros(len(d.v))
        bits[active] = 1
        if not np.array_equal(matrix @ bits, values):
            raise ValueError("Did not enforce conditioning")
    return active


def assess(g, target):
    counts = dict.fromkeys(
        (
            "valid",
            "names",
            "roster",
            "mask_exact",
            "named_exact",
            "exact",
            "tp",
            "pred",
        ),
        0,
    )
    if g["status"] != "ok":
        return counts
    x = structure_of(g)

    def mask(t):
        return {k for a, b, _ in t[1] for k in (a, b)}

    return {
        "valid": 1,
        "names": int(x[0].keys() == target[0].keys()),
        "roster": int(x[0] == target[0]),
        "mask_exact": int(x[0] == target[0] and mask(x) == mask(target)),
        "named_exact": int(x[0] == target[0] and edges(x) == edges(target)),
        "exact": int(contour_key(*x) == contour_key(*target)),
        "tp": len(edges(x) & edges(target)),
        "pred": len(x[1]),
    }


def run(paired, fit, graphs, audit, out, pilot):
    model = read(fit / "protocol.json")
    gen = read(graphs / "protocol.json")
    old = read(audit / "protocol.json")
    source = paired / "geometry.val.jsonl"
    if (
        model["pilot"]
        or gen["pilot"]
        or model["paired"] != digest(paired / "paired.json")
        or digest(source) != read(paired / "paired.json")["val"]["geometry"]["sha256"]
        or gen["fit"] != digest(fit / "protocol.json")
        or old["plans"] != digest(graphs / "protocol.json")
        or gen["graphs"] != digest(graphs / "graphs.json")
        or old["rows"] != digest(audit / "rows.csv")
        or any(
            model["files"][k] != digest(fit / k) for k in ("inventory.npy", "prob.npy")
        )
    ):
        raise ValueError("Wrong frozen study")
    d = Decoder(model["vocabulary"])
    vocab = set(d.v)
    probs = np.load(fit / "prob.npy", allow_pickle=False)
    prior = d.scores(np.load(fit / "inventory.npy", allow_pickle=False).mean(0))
    base = read(graphs / "graphs.json")
    original = [r for r in rows(audit / "rows.csv") if r["method"] == "joint"]
    cases = list(records(source))
    if not len(cases) == len(original) == len(probs) == len(base) == 500:
        raise ValueError("Unpaired cohort")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "audit": digest(audit / "protocol.json"),
            "modes": list(MODES),
        },
    )
    table = []
    n = 8 if pilot else 500
    for i in range(1, n + 1):
        old = original[i - 1]
        if (
            int(old["rank"]) != i
            or base[i - 1]["rank"] != i
            or cases[i - 1]["split"] != "val"
        ):
            raise ValueError("Wrong validation design")
        path = out / f"case_{i:03d}.json"
        if not path.exists():
            obj = json.loads(target_of(cases[i - 1]))
            target = structure(obj)
            truth = factors(obj)
            supported = int(set(truth) <= vocab)
            if supported != int(old["supported"]):
                raise ValueError("Support changed")
            s = d.scores(probs[i - 1])
            graphs_i = {"joint": base[i - 1]["joint"]}
            block = []
            for m in MODES:
                if m != "joint":
                    active = force(d, prior if m == "prior_masks" else s, truth, m)
                    graphs_i[m] = d.graph(active, "joint")
                counts = assess(graphs_i[m], target)
                if m == "joint" and any(
                    counts[k] != int(old[k])
                    for k in ("valid", "roster", "exact", "tp", "pred")
                ):
                    raise ValueError("Not the same baseline")
                if supported and not counts["valid"]:
                    raise ValueError("Failed despite known feasible target")
                block.append(
                    {
                        "rank": i,
                        "method": m,
                        "unseen": int(old["unseen"]),
                        "supported": supported,
                        "target": len(target[1]),
                        **counts,
                    }
                )
            record_json(path, {"rows": block, "graphs": graphs_i})
        saved = read(path)["rows"]
        if [(r["rank"], r["method"]) for r in saved] != [(i, m) for m in MODES]:
            raise ValueError("Bad checkpoint")
        table.extend(saved)
        if i % 50 == 0:
            print(i, flush=True)
    totals = []
    for support in ("total", "seen", "unseen"):
        for m in MODES:
            group = [
                r
                for r in table
                if r["method"] == m
                and (support == "total" or r["unseen"] == int(support == "unseen"))
            ]
            totals.append(
                {
                    "support": support,
                    "method": m,
                    "n": len(group),
                    **{
                        k: sum(r[k] for r in group)
                        for k in table[0]
                        if k not in ("rank", "method", "unseen")
                    },
                }
            )
    write(out / ("pilot.csv" if pilot else "summary.csv"), totals)
    print("complete", len(table))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "fit", "graphs", "audit", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--pilot", action="store_true")
    run(**vars(p.parse_args()))
