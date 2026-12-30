"""Locate the first cost exclusion on S337 misses without reusing labels as predictions."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from stitch_topology import structure

from experiments.structure import anonymous_cost as bound
from experiments.structure import full_menu_grade as grade

draw = grade.draw
store = draw.store
prior = draw.prior
vote = draw.vote
boundary = draw.boundary
STUDY = "anonymous_gaps"
SPEC = Path("docs/anonymous-score-gaps.md")
REASONS = (
    "correct",
    "counts",
    "partners",
    "ports",
    "tied",
    "impossible",
    "unknown",
    "failed",
)


def evaluate(i, items, sig, ref, menu, scores):
    row, prev = items
    if prev["input"][draw.STUDY] != sig[draw.STUDY]:
        raise ValueError("Different predictions")
    logits = np.stack([scores[k][0][i - 1] for k in vote.MODELS])
    y, p, _, d = draw.masses(
        logits, menu.starts, menu.parent, menu.checker.groups, menu.cat
    )
    z = (p + d) / 2
    search = menu.checker
    v = row["plans"]["count"]
    draw.dec.check(search, menu.bank, v, y, z)
    tags = {k: prev[k] for k in ("missing", "novel", "unseen")}
    if not prev["missing"]:
        return {**tags, "reason": "skip"}
    if "actions" not in v:
        return {**tags, "reason": "failed"}
    target = structure(json.loads(ref["geometry_text"]))
    cost = search.costs(z)[0]
    c = float(cost[search.offsets[:-1] + np.asarray(v["picks"])].sum())
    hit = vote.compare(vote.shape(v["actions"]), target)["incidence"]
    if hit != prev["results"]["count"]["incidence"]:
        raise ValueError("Prediction grade mismatch")
    return {**tags, **bound.compare_cost(search, target, cost, c, hit)}


def tables(rows):
    stats = []
    for name, n in (("all", 116), ("unseen", 59), ("novel", 30)):
        sub = [r for r in rows if r["missing"] and (name == "all" or r[name])]
        if len(sub) != n or any(r["reason"] not in REASONS for r in sub):
            raise ValueError("Different cases")
        resolved = [
            r
            for r in sub
            if r["reason"] in ("counts", "partners", "ports", "tied", "correct")
        ]
        gap = [max(0, r["f"]["cost"] - r["c"]) for r in resolved]
        stats.append(
            {
                "group": name,
                "n": n,
                **{k: sum(r["reason"] == k for r in sub) for k in REASONS},
                "resolved": len(gap),
                "gap_sum_micro": round(1e6 * sum(gap)),
                "median_micro": round(1e6 * float(np.median(gap))) if gap else -1,
                "under_one": sum(g + bound.EPS < 1 for g in gap),
            }
        )
    return {"anonymous_gaps.csv": stats}


@torch.no_grad()
def run(
    features,
    data,
    serial,
    plain,
    root,
    tower,
    cells,
    paired,
    refs,
    archive,
    probe,
    full,
    published,
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    params = features, data, serial, plain, tower, cells
    loaded = []
    ids = {}
    for module in (prior, boundary):
        cfg = read(root / module.STUDY / "protocol.json")
        if cfg["code"] != digest(Path(module.__file__)):
            raise ValueError("Different decoder")
        ids[module.STUDY] = cfg["fit"]
        loaded.append(module.load_bank(root, *params, cfg["fit"]))
    (ma, a, pa), (mb, b, pb) = loaded
    if ma != mb or pa != pb or not np.array_equal(a["height"][1], b["height"][1]):
        raise ValueError("Different images or vocabularies")
    if any(read(root / k / "protocol.json")["paired"] != pa for k in vote.ARCHIVES):
        raise ValueError("Archive pairing")
    menu = draw.Menu(ma)
    scores = {**a, **b}
    cfg = read(root / grade.STUDY / "protocol.json")
    pc = read(root / draw.STUDY / "protocol.json")
    if (
        cfg["paired"] != pa
        or pa != digest(paired / "paired.json")
        or cfg["refs"] != digest(refs)
        or pc["fit"] != ids
        or pc["code"] != digest(Path(draw.__file__))
        or cfg["code"] != digest(Path(grade.__file__))
    ):
        raise ValueError("Pairing or fit drift")
    archives = {draw.STUDY: cfg["archives"][draw.STUDY], grade.STUDY: archive}
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "paired": pa,
        "refs": cfg["refs"],
        "archives": archives,
        "modules": [
            digest(Path(m.__file__)) for m in (draw, grade, store, bound, bound.support)
        ],
        "helpers": signature(
            (
                "anonymous_cover",
                "propose_bundle_graphs",
                "audit_sewn_order",
                "decode_boundary_bundles",
            )
        ),
    }
    pop = store.old.cohort(paired, refs)
    out = root / STUDY
    store.old.private(root)
    if probe:
        if full or published:
            raise ValueError("Separate pilot required")
        out.mkdir(exist_ok=True)
        index = {k: store.old.bind(root / k, h) for k, h in archives.items()}
        picked = {}
        for i in range(1, 501):
            name = f"case_{i:03d}.json"
            sig = {k: v[name] for k, v in index.items()}
            rec = store.old.checked(root / grade.STUDY, index[grade.STUDY], i)
            if not rec["missing"]:
                continue
            items = [store.old.checked(root / draw.STUDY, index[draw.STUDY], i), rec]
            picked[str(i)] = evaluate(i, items, sig, pop[i - 1], menu, scores)
            print("probe", len(picked), flush=True)
            if len(picked) == 8:
                break
        if len(picked) != 8:
            raise ValueError("Missing pilot")
        record_json(out / "probe.json", {"tag": tag, "results": picked})
        return
    pilot = read(out / "probe.json")
    if pilot["tag"] != tag or len(pilot["results"]) != 8:
        raise ValueError("Invalid pilot")
    if full:
        store.old.base.check(out, "first")

    def process(i, items, sig):
        result = evaluate(i, items, sig, pop[i - 1], menu, scores)
        if str(i) in pilot["results"] and result != pilot["results"][str(i)]:
            raise ValueError("Pilot disagreement")
        return result

    store.stage(root, STUDY, tag, full, published, process, tables)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "root",
        "tower",
        "cells",
        "paired",
        "refs",
    ):
        parser.add_argument(k, type=Path)
    parser.add_argument("archive")
    for k in ("probe", "full", "published"):
        parser.add_argument("--" + k, action="store_true")
    run(**vars(parser.parse_args()))
