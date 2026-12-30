"""Diagnostic with successively supplied named external links and all stitch counts."""

import argparse
import hashlib
import json
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read
from scipy.optimize import Bounds, LinearConstraint, milp

from experiments.structure import grade_crossed_sets as old

cross = old.cross
store = old.store
pred = old.pred
prev = old.prev
levels = old.levels
SPEC = Path("docs/supplied-connectivity.md")
STUDY = "supplied_connectivity"
STEPS = ("names", "external", "graph")
FAIL = ("unavailable_panel", "pair", "multiplicity", "infeasible", "node_limit")
FIELDS = (*levels.FIELDS, "kind", "donor", "full")


def counts(target, step):
    return Counter(
        tuple(sorted((a[0], b[0])))
        for a, b, _ in target[1]
        if step == "graph" or a[0] != b[0]
    )


def restrict(s, names, links, step):
    if step not in STEPS[1:]:
        raise ValueError(step)
    panels = {k[0] for k in s.keys if len(k) == 1}
    if not names <= panels:
        return "unavailable_panel"
    if not links.keys() <= set(s.keys):
        return "pair"
    allowed = np.ones(len(s.ind), dtype=bool)
    for key, l, r in zip(s.keys, s.offsets[:-1], s.offsets[1:], strict=True):
        if len(key) == 1:
            allowed[l:r] = s.classes[l:r] == int(key[0] in names)
        elif step == "graph":
            allowed[l:r] = s.classes[l:r] == links[key]
        elif key[0] != key[1]:
            allowed[l:r] = (s.classes[l:r] > 0) == (links[key] > 0)
        if not allowed[l:r].any():
            return "multiplicity"
    return allowed


def solve(s, z, allowed, prior):
    if isinstance(allowed, str):
        return {"failure": allowed}
    for v in prior:
        if "actions" in v and allowed[s.offsets[:-1] + v["picks"]].all():
            return v
    fine, broad = s.costs(z)
    idx = s.ind[allowed]
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Unrecognized options detected.*threads.*"
        )
        result = milp(
            fine[idx],
            integrality=1,
            bounds=Bounds(0, 1),
            constraints=LinearConstraint(s.A[:, idx], s.lo, s.hi),
            options={"threads": 1, "mip_rel_gap": 0.0, "node_limit": 2000},
        )
    if not result.success:
        if result.status not in (1, 2):
            raise ValueError(result.message)
        return {"failure": "node_limit" if result.status == 1 else "infeasible"}
    ids = idx[np.rint(result.x).astype(bool)]
    o = s.unpack(ids, fine, broad)
    if abs(result.fun - o["fine"]) > 1e-5:
        raise ValueError("Objective mismatch")
    return {
        "picks": o["picks"],
        "actions": o["actions"],
        "regret": round(o["fine"], 7),
        "mismatch": 0,
    }


def assess(i, items, sig, ref, reader, reg):
    previous, h = items
    if h["input"][cross.NAMES] != sig[cross.NAMES]:
        raise ValueError("Different named source")
    if not h["novel"]:
        return {"novel": False}
    target = prev.grade.old.structure(json.loads(ref["geometry_text"]))
    names = set(target[0])
    t = reg.keys(target)
    truth = prev.grade.expected(*prev.grade.reference(ref))
    desired = prev.ordered.counts(v[0] for v in truth.values())
    gt = prev.annotated(target, truth=truth)
    rings = {m: prev.rings(gt, m == "sewn") for m in ("sewn", "exact")}
    plans = {}
    results = {}
    s = reader.search
    for step in STEPS:
        if step != "names":
            links = counts(target, step)
            allowed = restrict(s, names, links, step)
        for arm in cross.ARMS:
            label = step + "_" + arm
            raw, z = [a[i - 1] for a in reader.scores[arm]]
            if step == "names":
                v = previous["plans"][arm]
            else:
                prior = [plans[k + "_" + arm] for k in STEPS[: STEPS.index(step)]]
                v = solve(s, z, allowed, prior)
                if "operations" not in v:
                    v = cross.dec.attach(s, v, reader.bank, raw)
            cross.dec.check(s, reader.bank, v, raw, z)
            plans[label] = v
            result = dict.fromkeys(FIELDS, 0)
            if "actions" in v:
                data = levels.named(v)
                if set(data[0]) != names:
                    raise ValueError("Different names")
                if step != "names":
                    other = counts(data, step)
                    if set(other) != set(links) or (step == "graph" and other != links):
                        raise ValueError("Connectivity drift")
                match = levels.compare(reg.keys(data), t)
                d = prev.ordered.judge(
                    v,
                    v["operations"],
                    rings,
                    desired,
                    {"exact": match["exact"], "sewn": match["oriented"]},
                )
                result = {**match, **{k: d[k] for k in ("kind", "donor", "full")}}
            elif v["failure"] not in FAIL:
                raise ValueError(v["failure"])
            if step == "names" and any(
                h["results"]["t" + arm[0]][k] != result[k] for k in FIELDS
            ):
                raise ValueError("Named baseline mismatch")
            results[label] = {
                **result,
                **{"fail_" + k: int(v.get("failure") == k) for k in FAIL},
            }
    return {
        "novel": True,
        "external_new": h["external_new"],
        "plans": plans,
        "results": results,
    }


def tables(rows):
    counts = []
    effects = []
    for grp, n in (("novel", 42), ("external_new", 14)):
        sub = [r["results"] for r in rows if r.get(grp)]
        if len(sub) != n:
            raise ValueError("Population drift")
        for arm in cross.ARMS:
            prior = None
            for step in STEPS:
                k = step + "_" + arm
                counts.append(
                    {
                        "group": grp,
                        "arm": k,
                        "n": n,
                        **{m: sum(w[k][m] for w in sub) for m in sub[0][k]},
                    }
                )
                if prior:
                    for m in ("incidence", "oriented", "kind", "donor", "full"):
                        d = [w[k][m] - w[prior][m] for w in sub]
                        effects.append(
                            {
                                "group": grp,
                                "arm": k,
                                "control": prior,
                                "metric": m,
                                "higher": d.count(1),
                                "lower": d.count(-1),
                            }
                        )
                prior = k
    return {
        "supplied_connectivity.csv": counts,
        "supplied_connectivity_pairs.csv": effects,
    }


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
    m, scores, h = pred.load_bank(
        root, features, data, serial, plain, tower, cells, trained
    )
    reader = cross.Reader(m, scores)
    src = read(root / old.STUDY / "protocol.json")
    before = read(root / cross.NAMES / "protocol.json")
    if (
        src["code"] != digest(Path(old.__file__))
        or src["refs"] != digest(refs)
        or src["paired"] != h
        or digest(paired / "paired.json") != h
        or before["fit"] != trained
        or before["code"] != digest(Path(cross.__file__))
    ):
        raise ValueError("Source drift")
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "refs": src["refs"],
        "paired": h,
        "fit": trained,
        "archives": {cross.NAMES: src["archives"][cross.NAMES], old.STUDY: receipt},
        "modules": [
            digest(Path(k.__file__))
            for k in (old, prev, cross, levels, pred, cross.dec, store)
        ],
        "helpers": src["helpers"],
    }
    pop = store.old.cohort(paired, refs)
    reg = levels.Registry()
    arc = {k: store.old.bind(root / k, v) for k, v in tag["archives"].items()}
    pilot = {}

    def grade(i, items, sig):
        v = assess(i, items, sig, pop[i - 1], reader, reg)
        if str(i) in pilot and checksum(v) != pilot[str(i)]:
            raise ValueError("Novel pilot drift")
        return v

    def checksum(v):
        return hashlib.sha256(json.dumps(v, sort_keys=True).encode()).hexdigest()

    for i in range(1, 501):
        r = store.old.checked(root / old.STUDY, arc[old.STUDY], i)
        if r["novel"]:
            sig = {k: v[f"case_{i:03d}.json"] for k, v in arc.items()}
            items = [store.old.checked(root / k, v, i) for k, v in arc.items()]
            pilot[str(i)] = checksum(grade(i, items, sig))
            if len(pilot) == 8:
                break
    if len(pilot) != 8:
        raise ValueError("Missing pilot")
    tag["pilot"] = pilot
    if full:
        store.old.base.check(root / STUDY, "first")
    store.stage(root, STUDY, tag, full, published, grade, tables)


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
