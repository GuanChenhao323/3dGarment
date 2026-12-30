"""Separate target credit from the gain available to legal rivals after decoding."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read

from experiments.structure import grade_degree_forest as grade
from experiments.structure import observed_graph_rivals as previous
from experiments.structure import supplied_connectivity as fixed

pred = grade.pred
store = pred.store
require = pred.check
SPEC = Path("docs/degree-forest-gap.md")
STUDY = "degree_forest_gap"
ARMS = grade.ARMS
TOL = 1e-4
METRICS = ("incidence", "oriented", "full")


def dissect(base, target, credit, gain, actual):
    initial = base - target
    remains = initial - credit
    gap = remains + gain
    require(min(initial, gain, gap) > -TOL and abs(gap - actual) < 1e-5)
    return {
        "initial": initial,
        "credit": credit,
        "gain": gain,
        "remains": remains,
        "gap": gap,
    }


def evaluate(i, items, sig, ref, prepared, graph):
    plans, base, prior, grades = items
    require(
        plans["input"][grade.prior] == sig[grade.prior]
        and grades["input"][pred.STUDY] == sig[pred.STUDY]
        and grades["input"][grade.prior] == sig[grade.prior]
        and grades["novel"] == prior["novel"]
    )
    if not grades["novel"]:
        return {"novel": False}
    require(prior["external_new"] == grades["external_new"])
    j = i - 1
    _, f, bank, raw, logits, _, scaled = prepared
    s = f.search
    z = logits[j]
    target = grade.grade.old.structure(json.loads(ref["geometry_text"]))
    cells = grade.reference_cells(target, f, graph)
    goal = prior["plans"]["graph_joint"]
    data = fixed.levels.named(goal)
    require(
        set(data[0]) == set(target[0])
        and fixed.counts(data, "graph") == fixed.counts(target, "graph")
    )

    def selected(v):
        pred.dec.check(s, bank, v, raw[j], z)
        return s.offsets[:-1] + v["picks"]

    t = selected(goal)
    require(np.array_equal(cells, f.selected(t)))
    b = selected(base["plans"]["joint"])
    out = {}
    for arm, win in {"joint": base["plans"]["joint"], **plans["plans"]}.items():
        if "actions" not in win:
            out[arm] = {"failure": win["failure"]}
            continue
        w = selected(win)
        if arm == "joint":
            credit = gain = actual_lift = 0.0
        else:
            vector = scaled[arm][j]
            tb, bb, wb = [float(vector[f.selected(u)].sum()) for u in (t, b, w)]
            require(
                round(tb * 1e6) == grades["true_score"][arm]
                and abs(wb - win["paired"]) < 1e-6
            )
            credit, gain, actual_lift = tb - bb, win["gain"], wb - tb
        g = dissect(
            float(z[b].sum()),
            float(z[t].sum()),
            credit,
            gain,
            float(z[w].sum() - z[t].sum()) + actual_lift,
        )
        out[arm] = {**g, **{m: grades["results"][arm][m] for m in METRICS}}
    return {
        "novel": True,
        "external_new": grades["external_new"],
        "scores": out,
        "forced": {m: prior["results"]["graph_joint"][m] for m in METRICS},
    }


def tables(rows):
    totals = []
    tests = []
    for group, n in (("novel", 42), ("external_new", 14)):
        pop = [r for r in rows if r.get(group)]
        require(len(pop) == n)
        for scope in ("all", "missed"):
            subset = [
                r
                for r in pop
                if scope == "all" or not r["scores"]["joint"]["incidence"]
            ]
            for arm in ARMS:
                good = [r for r in subset if "failure" not in r["scores"][arm]]
                v = [r["scores"][arm] for r in good]
                row = {
                    "group": group,
                    "scope": scope,
                    "arm": arm,
                    "n": len(subset),
                    "failed": len(subset) - len(v),
                }
                for key in ("initial", "credit", "gain", "gap"):
                    row[key + "_sum_micro"] = round(1e6 * sum(x[key] for x in v))
                for m in METRICS:
                    row[m] = sum(x[m] for x in v)
                    row["forced_" + m] = sum(r["forced"][m] for r in subset)
                for label, cond in (
                    ("wins", lambda d: d < -TOL),
                    ("ties", lambda d: abs(d) <= TOL),
                    ("loses", lambda d: d > TOL),
                ):
                    u = [x for x in v if cond(x["remains"])]
                    row[label] = len(u)
                    row[label + "_behind"] = sum(x["gap"] > TOL for x in u)
                totals.append(row)
            for ctrl in ("joint", "mean", "shift", "both"):
                arms = ("joint", "shift") if ctrl == "both" else (ctrl,)
                diffs = []
                for r in subset:
                    h = r["scores"]
                    if any("failure" in h[k] for k in ("aligned", *arms)):
                        continue
                    diffs.append(min(h[k]["gap"] for k in arms) - h["aligned"]["gap"])
                tests.append(
                    {
                        "group": group,
                        "scope": scope,
                        "control": ctrl,
                        "n": len(subset),
                        "missing": len(subset) - len(diffs),
                        "narrower": sum(x > TOL for x in diffs),
                        "wider": sum(x < -TOL for x in diffs),
                        "ties": sum(abs(x) <= TOL for x in diffs),
                    }
                )
    return {"degree_gap_totals.csv": totals, "degree_gap_paired.csv": tests}


@torch.no_grad()
def run(
    features,
    data,
    serial,
    plain,
    paired,
    root,
    tower,
    cells,
    refs,
    receipt,
    full,
    published,
):
    store.old.private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    store.old.bind(root / grade.STUDY, receipt)
    src = read(root / grade.STUDY / "protocol.json")
    cfg = read(root / pred.STUDY / "protocol.json")
    before = read(root / fixed.STUDY / "protocol.json")
    prepared = pred.prepare(
        features, data, serial, plain, root, tower, cells, cfg["fit"]
    )
    graph = read(root / pred.fit.STUDY / "all/done.json")["graph"]
    require(
        cfg == prepared[0]
        and src["code"] == digest(Path(grade.__file__))
        and src["refs"] == before["refs"] == digest(refs)
        and src["paired"]
        == before["paired"]
        == cfg["paired"]
        == digest(paired / "paired.json")
        and before["code"] == digest(Path(fixed.__file__))
    )
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "refs": src["refs"],
        "paired": cfg["paired"],
        "fit": cfg["fit"],
        "archives": {
            pred.STUDY: src["archives"][pred.STUDY],
            grade.prior: pred.CONTROL,
            fixed.STUDY: previous.SUPPLIED,
            grade.STUDY: receipt,
        },
        "modules": [
            digest(Path(k.__file__))
            for k in (grade, pred, store, previous, fixed, fixed.levels, pred.dec)
        ],
    }
    pop = store.old.cohort(paired, refs)
    arc = {k: store.old.bind(root / k, v) for k, v in tag["archives"].items()}
    pilot = {}

    def process(i, items, sig):
        v = evaluate(i, items, sig, pop[i - 1], prepared, graph)
        if str(i) in pilot:
            require(checksum(v) == pilot[str(i)])
        return v

    def checksum(v):
        return hashlib.sha256(json.dumps(v, sort_keys=True).encode()).hexdigest()

    for i in range(1, 501):
        r = store.old.checked(root / grade.STUDY, arc[grade.STUDY], i)
        if r["novel"]:
            sig = {k: v[f"case_{i:03d}.json"] for k, v in arc.items()}
            items = [store.old.checked(root / k, v, i) for k, v in arc.items()]
            pilot[str(i)] = checksum(process(i, items, sig))
            if len(pilot) == 8:
                break
    require(len(pilot) == 8)
    tag["pilot"] = pilot
    if full:
        store.old.base.check(root / STUDY, "first")
    store.stage(root, STUDY, tag, full, published, process, tables)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (*pred.fit.original.height.ARGS, "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("receipt")
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
