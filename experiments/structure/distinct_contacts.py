"""Isolate the number of distinct contacts from roster and partner supervision."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read

from experiments.structure import fixed_two_totals as two
from experiments.structure.check_two_totals import direct

pred, grade, store, fixed, require = (
    two.pred,
    two.grade,
    two.store,
    two.fixed,
    two.require,
)
SPEC = Path("docs/distinct-contacts.md")
STUDY = "distinct_contacts"
RECEIPT = "0b597699e531805eb87507c162fdc5a8b4ace10aecbde9b3c82509dc05dcd564"
PARENT = {"k": "a", "tk": "t", "tkn": "tk", "tkp": "tkn"}
EDGES = [*PARENT.items(), ("tk", "k"), ("graph", "tkp")]
FIELDS = (*two.FIELDS, "k", "roster", "partners")


def constraints(s, arm, target):
    names = set(target[0])
    links = set(fixed.counts(target, "external"))
    external = np.array([len(key) == 2 and key[0] != key[1] for key in s.keys])
    active = s.classes > 0
    count = (external[s.groups] & active).astype(float)
    if arm == "k":
        return count[None, :], np.array([len(links)])
    if arm not in PARENT:
        raise ValueError(arm)
    rows = [*two.constraints(s), count]
    totals = [len(names), len(target[1]), len(links)]
    if arm in ("tkn", "tkp"):
        present = np.array([key[0] in names for key in s.keys])
        reject = s.is_panel & (active != present[s.groups])
        require(names <= {key[0] for key in s.keys if len(key) == 1})
        if arm == "tkp":
            require(links <= set(s.keys))
            wanted = np.array([key in links for key in s.keys])
            reject |= external[s.groups] & (active != wanted[s.groups])
        # A zero sum of nonnegative forbidden choices removes every one.
        rows.append(reject.astype(float))
        totals.append(0)
    return np.stack(rows), np.array(totals)


def assess(data, target, arm):
    links = set(fixed.counts(data, "external"))
    truth = set(fixed.counts(target, "external"))
    stats = {
        "k": int(len(links) == len(truth)),
        "roster": int(set(data[0]) == set(target[0])),
        "partners": int(links == truth),
    }
    if arm not in ("a", "t"):
        require(stats["k"])
    if arm not in ("a", "k"):
        require(tuple(map(len, data)) == tuple(map(len, target)))
    if arm in ("tkn", "tkp", "graph"):
        require(stats["roster"])
    if arm in ("tkp", "graph"):
        require(stats["partners"])
    if arm == "graph":
        require(fixed.counts(data, "graph") == fixed.counts(target, "graph"))
    return stats


def evaluate(i, items, sig, pop, reg, search, m, logits):
    source, original, named = items
    if not source["novel"]:
        return {"novel": False}
    ref = pop[i - 1]
    target = grade.grade.old.structure(json.loads(ref["geometry_text"]))
    truth = grade.grade.expected(*grade.grade.reference(ref))
    gt = grade.annotated(target, truth=truth)
    rings = {k: grade.rings(gt, k == "sewn") for k in ("sewn", "exact")}
    desired = grade.ordered.counts(v[0] for v in truth.values())
    keys = reg.keys(target)
    raw, z = [x[i - 1] for x in logits["joint"]]
    z = z.astype(float)
    plans = {
        "a": original["plans"]["joint"],
        "t": source["plans"]["self"]["plan"],
        "graph": named["plans"]["graph_joint"],
    }
    baseline = {
        "a": source["auto"],
        "t": source["plans"]["self"]["stats"],
        "graph": source["named"],
    }
    out = {}
    for arm in ("a", "t", "graph", *PARENT):
        reused = 0
        if arm in PARENT:
            rows, counts = constraints(search, arm, target)
            plan, reused = two.solve(search, z, rows, counts, plans[PARENT[arm]])
            if "actions" in plan and not reused:
                plan = pred.dec.attach(search, plan, m["bank"], raw)
            plans[arm] = plan
        plan = plans[arm]
        stats = dict.fromkeys(FIELDS, 0)
        score = None
        if "actions" in plan:
            pred.dec.check(search, m["bank"], plan, raw, z)
            data = fixed.levels.named(plan)
            stats.update(assess(data, target, arm))
            stats.update(fixed.levels.compare(reg.keys(data), keys))
            stats.update(two.old.measure(plan, reg, keys, desired, rings))
            require(all(stats[k] == v for k, v in direct(data, target).items()))
            score = round(1e6 * z[search.offsets[:-1] + plan["picks"]].sum())
            if arm in baseline:
                require(all(stats[k] == v for k, v in baseline[arm].items()))
        else:
            require(arm in PARENT and plan["failure"] in ("node_limit", "infeasible"))
        out[arm] = {"plan": plan, "stats": stats, "score": score, "reuse": reused}
    score = {k: v["score"] for k, v in out.items()}
    require(score["t"] - score["graph"] == source["plans"]["self"]["gap"])
    for a, b in EDGES + [("t", "a")]:
        if None not in (score[a], score[b]):
            require(score["graph"] - two.TOL <= score[a] <= score[b] + two.TOL)
    return {"novel": True, "external_new": source["external_new"], "plans": out}


def tables(rows):
    counts = []
    pairs = []
    for group, n in (("novel", 42), ("external_new", 14)):
        sub = [r["plans"] for r in rows if r["novel"] and r[group]]
        require(len(sub) == n)
        for arm in ("a", "k", "t", "tk", "tkn", "tkp", "graph"):
            plans = [r[arm] for r in sub]
            counts.append(
                {
                    "group": group,
                    "arm": arm,
                    "n": n,
                    "reuse": sum(v["reuse"] for v in plans),
                    **{
                        k: sum(v["plan"].get("failure") == k for v in plans)
                        for k in ("node_limit", "infeasible")
                    },
                    **{k: sum(v["stats"][k] for v in plans) for k in FIELDS},
                }
            )
        for a, b in EDGES:
            for k in ("external", "incidence", "oriented", "donor", "full"):
                d = [r[a]["stats"][k] - r[b]["stats"][k] for r in sub]
                pairs.append(
                    {
                        "group": group,
                        "arm": a,
                        "control": b,
                        "metric": k,
                        "n": n,
                        "higher": d.count(1),
                        "lower": d.count(-1),
                        "tie": d.count(0),
                    }
                )
    return {"distinct_contacts.csv": counts, "distinct_contacts_pairs.csv": pairs}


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
    src = read(root / two.STUDY / "protocol.json")
    require(
        receipt == RECEIPT
        and src["fit"] == trained
        and src["code"] == digest(Path(two.__file__))
        and src["refs"] == digest(refs)
        and src["paired"] == h == digest(paired / "paired.json")
    )
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "paired": h,
        "fit": trained,
        "refs": src["refs"],
        "archives": {
            two.STUDY: receipt,
            grade.prior: pred.CONTROL,
            fixed.STUDY: two.old.SUPPLIED,
        },
        "modules": [
            digest(Path(v.__file__))
            for v in (
                two,
                grade,
                pred,
                store,
                two.old,
                fixed,
                fixed.levels,
                grade.ordered,
                pred.dec,
            )
        ],
        "checker": digest(Path(__file__).with_name("check_two_totals.py")),
    }
    pop = store.old.cohort(paired, refs)
    reg = fixed.levels.Registry()
    keys = list(map(tuple, m["keys"]))
    vocab = [
        [tuple(map(tuple, v)) if len(k) == 2 else tuple(v) for v in s]
        for k, s in zip(keys, m["vocab"], strict=True)
    ]
    search = pred.dec.Search(keys, vocab)
    arc = {k: store.old.bind(root / k, v) for k, v in tag["archives"].items()}
    pilot = {}

    def process(i, items, sig):
        v = evaluate(i, items, sig, pop, reg, search, m, logits)
        if str(i) in pilot:
            require(checksum(v) == pilot[str(i)])
        return v

    def checksum(v):
        return hashlib.sha256(json.dumps(v, sort_keys=True).encode()).hexdigest()

    for i in range(1, 501):
        r = store.old.checked(root / two.STUDY, arc[two.STUDY], i)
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
