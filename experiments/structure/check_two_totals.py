"""Reconstruct totals, score bounds and grades of stored plans without another MILP search."""

import argparse
import json
from pathlib import Path

import networkx as nx
import numpy as np
import torch
from check_plan_evidence import render
from predict_stitch_program import digest, read

from experiments.structure import fixed_two_totals as study

require = study.require
pred = study.pred
grade = study.grade
archive = study.store.old


def multigraph(data):
    sizes, stitches = data
    graph = nx.MultiGraph()
    graph.add_nodes_from(sizes)
    for a, b, _ in stitches:
        require(a[0] in sizes and b[0] in sizes)
        graph.add_edge(a[0], b[0])
    return graph


def direct(data, target):
    # Direct isomorphism checks include isolated panels and self seams.
    a, b = multigraph(data), multigraph(target)
    x, y = nx.Graph(a), nx.Graph(b)
    contact = nx.is_isomorphic(x, y)
    for g in (x, y):
        g.remove_edges_from(list(nx.selfloop_edges(g)))
    return {
        "panels": int(len(a) == len(b)),
        "external_count": int(len(a) == len(b) and x.size() == y.size()),
        "external": int(nx.is_isomorphic(x, y)),
        "self_contacts": int(contact),
        "incidence": int(nx.is_isomorphic(a, b)),
    }


def validate_one(source, obs, ref, search, m, logits, reg, lookup):
    target = grade.grade.old.structure(json.loads(ref["geometry_text"]))
    keys = reg.keys(target)
    truth = grade.grade.expected(*grade.grade.reference(ref))
    desired = grade.ordered.counts(v[0] for v in truth.values())
    gt = grade.annotated(target, truth=truth)
    rings = {k: grade.rings(gt, k == "sewn") for k in ("sewn", "exact")}
    failures = 0
    for k in study.VIEWS:
        result = source["plans"][k]
        rank = obs["substitutes"][k]
        require(result["rank"] == rank)
        raw, z = (v[rank - 1] for v in logits["joint"])
        z = z.astype(float)
        original = lookup(rank)
        pred.dec.check(search, m["bank"], original, raw, z)
        plan = result["plan"]
        fits = "actions" in original and (
            len(original["slots"]),
            len(original["stitches"]),
        ) == (len(target[0]), len(target[1]))
        require(fits == bool(result["reuse"]))
        if fits:
            require(original == plan)
        if "actions" not in plan:
            require(
                plan["failure"] in ("node_limit", "infeasible")
                and result["gap"] is None
                and result["stats"] == dict.fromkeys(study.FIELDS, 0)
            )
            failures += 1
            continue
        pred.dec.check(search, m["bank"], plan, raw, z)
        data = study.fixed.levels.named(plan)
        require(
            tuple(map(len, data))
            == tuple(map(len, target))
            == (len(plan["slots"]), len(plan["stitches"]))
        )
        stats = direct(data, target)
        stats.update(
            {
                key: int(value)
                for key, value in grade.grade.grade(plan, target, truth).items()
                if key in ("oriented", "exact")
            }
        )
        match = study.old.measure(plan, reg, keys, desired, rings)
        require(all(stats[key] == match[key] for key in ("incidence", "oriented")))
        stats.update(match)
        require(stats == result["stats"])
        starts = search.offsets[:-1]
        fine = z[starts + plan["picks"]]
        original_upper = np.maximum.reduceat(z, starts).sum() - original["regret"]
        value = fine.sum()
        require(value <= original_upper + 1e-4)
        bound = obs["scores"]["joint"]["views"][k]
        require(
            round(1e6 * value) - bound["target"] == result["gap"]
            and result["gap"] >= -study.TOL
        )
    return failures


@torch.no_grad()
def run(
    features,
    data,
    serial,
    plain,
    root,
    tower,
    cells,
    trained,
    paired,
    refs,
    receipt,
    published,
):
    archive.private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    folder = root / study.STUDY
    index = archive.bind(folder, receipt)
    meta = read(folder / "protocol.json")
    m, logits, h = pred.load_bank(
        root, features, data, serial, plain, tower, cells, trained
    )
    require(
        meta["code"] == digest(Path(study.__file__))
        and meta["spec"] == digest(study.SPEC)
        and meta["paired"] == h == digest(paired / "paired.json")
        and meta["fit"] == trained
        and meta["refs"] == digest(refs)
    )
    inputs = meta["archives"]
    require(
        inputs[study.image.STUDY] == study.MARGIN
        and inputs[study.old.STUDY] == study.RECEIPT
    )
    arc = {k: archive.bind(root / k, v) for k, v in inputs.items()}
    original = archive.bind(root / grade.prior, pred.CONTROL)

    def lookup(j):
        return archive.checked(root / grade.prior, original, j)["plans"]["joint"]

    keys = list(map(tuple, m["keys"]))
    vocab = [
        [tuple(map(tuple, v)) if len(k) == 2 else tuple(v) for v in s]
        for k, s in zip(keys, m["vocab"], strict=True)
    ]
    search = pred.dec.Search(keys, vocab)
    reg = study.fixed.levels.Registry()
    pop = archive.cohort(paired, refs)
    rows = []
    failed = 0
    n = 0
    for i in range(1, 501):
        r = archive.checked(folder, index, i)
        require(r["input"] == {k: v[f"case_{i:03d}.json"] for k, v in arc.items()})
        obs = archive.checked(root / study.image.STUDY, arc[study.image.STUDY], i)
        require(r["novel"] == obs["novel"])
        if r["novel"]:
            n += 1
            hist = archive.checked(root / study.old.STUDY, arc[study.old.STUDY], i)[
                "scores"
            ]["joint"]
            require(
                r["external_new"] == obs["external_new"]
                and hist["forced"] == r["named"]
                and all(r["auto"][k] == v for k, v in hist["auto"].items())
            )
            failed += validate_one(r, obs, pop[i - 1], search, m, logits, reg, lookup)
        rows.append(r)
    require(n == 42)
    for name, records in study.tables(rows).items():
        buf = render(records)
        require(buf == (folder / "all" / name).read_bytes())
        if published:
            require(buf == Path("reports", name).read_bytes())
    print(
        "Verified",
        len(rows),
        "rows",
        3 * n - failed,
        "completed plans",
        failed,
        "failures",
        receipt,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in pred.fit.height.ARGS:
        if k != "paired":
            p.add_argument(k, type=Path)
    p.add_argument("trained")
    for k in ("paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("receipt")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
