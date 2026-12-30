"""Check whether an observed training layout can outrank the target graph."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read

from experiments.structure import grade_observed_graph as grade
from experiments.structure import supplied_connectivity as fixed

pred = grade.pred
store = grade.store
SPEC = Path("docs/observed-graph-rivals.md")
STUDY = "observed_graph_rivals"
SUPPLIED = "165ff521f5308ce9bc68af407460fe11199237bd08a05b92476c36e7d8763e06"
ARMS = grade.ARMS
METRICS = ("incidence", "oriented", "kind", "donor", "full")


def require(ok):
    if not ok:
        raise ValueError("Inconsistent named-graph comparison")


def status(w, t, b):
    require(w >= max(t, b) - 1e-4)
    if w <= t + 1e-4:
        return "tie"
    return "seen_decisive" if b > t + 1e-4 else "new_only"


class Rivals:
    def __init__(self, search, y):
        self.search = search
        self.bank = pred.fit.loss.Bank(y, search.offsets[:-1], search.classes)
        require(len(y) == 10000 and self.bank.rows == 4392 and self.bank.count == 2357)
        self.seen = set(map(tuple, self.bank.plans))
        self.graphs = set(map(tuple, search.classes[self.bank.plans]))
        require(len(self.graphs) == 2357)

    def compute(self, z, win, goal):
        a = self.search.offsets[:-1] + win["picks"]
        b = self.search.offsets[:-1] + goal["picks"]
        x = np.asarray(z, dtype=np.float64)
        allscores = x[self.bank.plans].sum(axis=1)
        best = int(np.argmax(allscores))
        w, t, v = x[a].sum(), x[b].sum(), allscores[best]
        cls = self.search.classes
        require(tuple(cls[b]) not in self.graphs)
        seen = tuple(a) in self.seen
        graph = tuple(cls[a]) in self.graphs
        require(not seen or (graph and abs(w - v) <= 1e-4))
        return {
            "support": "layout" if seen else "graph_only" if graph else "neither",
            "decision": status(w, t, v),
            "best": best,
            "winner": round(1e6 * w),
            "target": round(1e6 * t),
            "rival": round(1e6 * v),
        }


def measure(plan, reg, keys, desired, rings):
    data = fixed.levels.named(plan)
    match = fixed.levels.compare(reg.keys(data), keys)
    direct = grade.ordered.judge(
        plan,
        plan["operations"],
        rings,
        desired,
        {"sewn": match["oriented"], "exact": match["exact"]},
    )
    return {k: (match if k in match else direct)[k] for k in METRICS}


def evaluate(i, items, sig, ref, reg, search, m, logits, check):
    row, base, prior, results = items
    require(
        row["input"][grade.prior] == sig[grade.prior]
        and results["input"][pred.STUDY] == sig[pred.STUDY]
        and results["input"][grade.prior] == sig[grade.prior]
        and results["novel"] == prior["novel"]
    )
    if not results["novel"]:
        return {"novel": False}
    require(results["external_new"] == prior["external_new"])
    target = grade.grade.old.structure(json.loads(ref["geometry_text"]))
    keys = reg.keys(target)
    truth = grade.grade.expected(*grade.grade.reference(ref))
    desired = grade.ordered.counts(v[0] for v in truth.values())
    gt = grade.annotated(target, truth=truth)
    rings = {k: grade.rings(gt, k == "sewn") for k in ("sewn", "exact")}
    names = set(target[0])
    links = fixed.counts(target, "graph")
    allowed = fixed.restrict(search, names, links, "graph")
    require(not isinstance(allowed, str))
    out = {}
    for arm in ARMS:
        raw, z = [a[i - 1] for a in logits[arm]]
        win = (base if arm == "joint" else row)["plans"][arm]
        pred.dec.check(search, m["bank"], win, raw, z)
        goal = fixed.solve(search, z, allowed, [win])
        if "actions" not in goal or "actions" not in win:
            out[arm] = {"failure": goal.get("failure", win.get("failure"))}
            continue
        if "operations" not in goal:
            goal = pred.dec.attach(search, goal, m["bank"], raw)
        pred.dec.check(search, m["bank"], goal, raw, z)
        data = fixed.levels.named(goal)
        require(set(data[0]) == names and fixed.counts(data, "graph") == links)
        if arm == "joint":
            old = prior["plans"]["graph_joint"]
            pred.dec.check(search, m["bank"], old, raw, z)
            require(abs(goal["regret"] - old["regret"]) < 1e-4)
            # Keep the historical tie choice after verifying its objective.
            goal = old
            data = fixed.levels.named(goal)
            require(set(data[0]) == names and fixed.counts(data, "graph") == links)
        a = measure(win, reg, keys, desired, rings)
        b = measure(goal, reg, keys, desired, rings)
        require(
            b["incidence"] and all(a[k] == results["results"][arm][k] for k in METRICS)
        )
        if arm == "joint":
            require(all(b[k] == prior["results"]["graph_joint"][k] for k in METRICS))
        summary = check.compute(z, win, goal)
        out[arm] = {"auto": a, "forced": b, "summary": summary, "plan": goal}
    return {"novel": True, "external_new": results["external_new"], "scores": out}


def tables(rows):
    totals = []
    for g, n in (("novel", 42), ("external_new", 14)):
        sub = [r["scores"] for r in rows if r.get(g)]
        require(len(sub) == n)
        for arm in ARMS:
            values = [s[arm] for s in sub if "failure" not in s[arm]]
            wrong = [v["summary"] for v in values if not v["auto"]["incidence"]]
            t = {
                "group": g,
                "arm": arm,
                "n": n,
                "failed": n - len(values),
                "wrong": len(wrong),
            }
            for method in ("auto", "forced"):
                for m in METRICS:
                    t[method + "_" + m] = sum(v[method][m] for v in values)
            for k, labels in (
                ("support", ("layout", "graph_only", "neither")),
                ("decision", ("seen_decisive", "new_only", "tie")),
            ):
                for l in labels:
                    t[l] = sum(r[k] == l for r in wrong)
                require(sum(t[l] for l in labels) == len(wrong))
            require(t["layout"] + t["new_only"] <= len(wrong))
            totals.append(t)
    return {"observed_graph_rivals.csv": totals}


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
    full,
    published,
):
    store.old.private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    m, logits, h = pred.load_bank(
        root, features, data, serial, plain, tower, cells, trained
    )
    src = read(root / grade.STUDY / "protocol.json")
    cfg = read(root / pred.STUDY / "protocol.json")
    before = read(root / fixed.STUDY / "protocol.json")
    require(
        src["code"] == digest(Path(grade.__file__))
        and src["refs"] == before["refs"] == digest(refs)
        and src["paired"] == before["paired"] == h == digest(paired / "paired.json")
        and cfg["fit"] == trained
        and cfg["code"] == digest(Path(pred.__file__))
        and before["code"] == digest(Path(fixed.__file__))
    )
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "refs": src["refs"],
        "paired": h,
        "fit": trained,
        "archives": {
            pred.STUDY: src["archives"][pred.STUDY],
            grade.prior: pred.CONTROL,
            fixed.STUDY: SUPPLIED,
            grade.STUDY: receipt,
        },
        "modules": [
            digest(Path(k.__file__))
            for k in (
                grade,
                pred,
                store,
                pred.fit.loss,
                fixed,
                fixed.levels,
                grade.ordered,
                pred.dec,
            )
        ],
    }
    pop = store.old.cohort(paired, refs)
    reg = fixed.levels.Registry()
    keys = list(map(tuple, m["keys"]))
    vocab = [
        [tuple(map(tuple, v)) if len(k) == 2 else tuple(v) for v in s]
        for k, s in zip(keys, m["vocab"], strict=True)
    ]
    search = pred.dec.Search(keys, vocab)
    _, _, train = pred.dec.backbone(features, data, serial, plain, "train")
    tk, tv, y, _ = pred.fit.reg.train_rows(data, paired, train, 10000)
    require(pred.fit.reg.compact([tk, tv]) == pred.fit.reg.compact([keys, vocab]))
    check = Rivals(search, y)
    arc = {k: store.old.bind(root / k, v) for k, v in tag["archives"].items()}
    pilot = {}

    def process(i, items, sig):
        v = evaluate(i, items, sig, pop[i - 1], reg, search, m, logits, check)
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
    for k in pred.fit.height.ARGS:
        if k != "paired":
            p.add_argument(k, type=Path)
    p.add_argument("trained")
    for k in ("paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("receipt")
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
