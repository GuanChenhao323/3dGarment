"""Check sealed transitions with direct graph matching and an independent vote count."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from check_plan_evidence import render
from predict_stitch_program import digest, read

from experiments.structure import grade_contact_votes as grade
from experiments.structure.check_two_totals import direct

pred, store, require = grade.pred, grade.store, grade.require
STUDY = "contact_vote_paths"
SPEC = Path("docs/contact-vote-audit.md")
PATHS = (
    "outside",
    "distant",
    "outvoted",
    "tied",
    "failed",
    "declined",
    "wrong_graph",
    "recovered",
)


def tally(near, old, d):
    ballots = [tuple(row[:d]) for row in near]
    votes = [ballots.count(x) for x in ballots]
    high = max(votes)
    return ballots[votes.index(high)], high, ballots.count(tuple(old[:d]))


def diagnose(seen, near, mode, tie, status, graph):
    if not seen:
        return "outside"
    if not near:
        return "distant"
    if not mode:
        return "outvoted"
    if tie:
        return "tied"
    if status in ("node_limit", "infeasible"):
        return "failed"
    if status == "decline":
        return "declined"
    require(status == "accept")
    return "recovered" if graph else "wrong_graph"


def event(near, old, info, d, target, support, before, after):
    mode, high, low = tally(near, old, d)
    truth = tuple(target[:d])
    correct = tuple(old[:d]) == truth
    final = tuple(info["final"][:d]) == truth
    present = truth in support
    local = any(tuple(x[:d]) == truth for x in near)
    require(not local or present)
    status = info["status"]
    require((mode, high, low) == (tuple(info["mode"]), info["high"], info["low"]))
    require((high == low) == (status == "keep"))
    require((not before or correct) and (not after or final))
    require(
        (final == correct and after == before)
        if status != "accept"
        else final == (truth == mode)
    )
    path = (
        "initial_correct"
        if correct
        else diagnose(present, local, mode == truth, high == low, status, after)
    )
    return {
        "initial_correct": int(correct),
        "initial_hidden": int(correct and not before),
        "seen": int(present),
        "neighbor": int(local),
        "mode": int(mode == truth),
        "top": int(high == low),
        "final": int(final),
        "fixed": int(not correct and final),
        "broken": int(correct and not final),
        "gain": int(after and not before),
        "loss": int(before and not after),
        "gain_from_correct": int(correct and after and not before),
        **{k: int(path == k) for k in PATHS},
    }


def evaluate(items, sig, ref, bank, s, raw, z, neighbors, support):
    row, original, results = items
    require(
        row["input"][grade.prior] == results["input"][grade.prior] == sig[grade.prior]
        and results["input"][pred.STUDY] == sig[pred.STUDY]
    )
    require(row["neighbors"] == neighbors.tolist())
    target = grade.grade.old.structure(json.loads(ref["geometry_text"]))
    expected = grade.totals(target)

    def check(v):
        pred.dec.check(s, bank, v, raw, z)
        ids = s.offsets[:-1] + v["picks"]
        data = grade.levels.named(v)
        return float(z[ids].sum()), grade.totals(data), direct(data, target)

    old = original["plans"]["joint"]
    oldscore, totals, prior = check(old)
    require(row["old"] == totals)
    require(all(results["results"]["joint"][k] == val for k, val in prior.items()))
    out = {}
    for d, k in enumerate(pred.ARMS, 2):
        info = row["votes"][k]
        v = row["plans"][k]
        if info["status"] in ("accept", "decline"):
            other, proposed, _ = check(info["alternate"])
            cost = oldscore - other
            require(
                proposed[:d] == info["mode"]
                and cost >= -1e-4
                and abs(cost - info["cost"]) < 1e-6
            )
            prefer = (
                math.log(2 * info["high"] + 1) - math.log(2 * info["low"] + 1)
                > cost + 1e-4
            )
            require((info["status"] == "accept") == prefer)
        require(v == (info["alternate"] if info["status"] == "accept" else old))
        _, final, stats = check(v)
        require(
            info["final"] == final
            and all(results["results"][k][j] == val for j, val in stats.items())
        )
        out[k] = event(
            row["neighbors"],
            totals,
            info,
            d,
            expected,
            support[d],
            prior["incidence"],
            stats["incidence"],
        )
    return {**{g: results[g] for g in grade.GROUPS if g != "all"}, "events": out}


def tables(rows):
    result = []
    for g, n in grade.GROUPS.items():
        sub = [r for r in rows if g == "all" or r[g]]
        require(len(sub) == n)
        for k in pred.ARMS:
            events = [v["events"][k] for v in sub]
            t = {j: sum(v[j] for v in events) for j in events[0]}
            require(sum(t[p] for p in PATHS) + t["initial_correct"] == n)
            require(t["final"] == t["initial_correct"] + t["fixed"] - t["broken"])
            require(t["fixed"] == t["recovered"] + t["wrong_graph"])
            require(t["gain"] == t["recovered"] + t["gain_from_correct"])
            result.append({"group": g, "arm": k, "n": n, **t})
    return {"contact_vote_paths.csv": result}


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
    plans,
    grades,
    full,
    published,
):
    store.old.private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg = read(root / pred.STUDY / "protocol.json")
    g = read(root / grade.STUDY / "protocol.json")
    require(
        g["archives"][pred.STUDY] == plans
        and g["refs"] == digest(refs)
        and g["code"] == digest(Path(grade.__file__))
        and cfg["code"] == digest(Path(pred.__file__))
    )
    m, old, h = pred.original.load_bank(
        root, features, data, serial, plain, tower, cells, cfg["fit"]
    )
    require(
        cfg["paired"] == h == g["paired"] == digest(paired / "paired.json")
        and cfg["spec"] == g["spec"] == digest(pred.SPEC)
    )
    raw, z = old["joint"]
    keys = list(map(tuple, m["keys"]))
    vocab = [
        [tuple(map(tuple, v)) if len(k) == 2 else tuple(v) for v in a]
        for k, a in zip(keys, m["vocab"], strict=True)
    ]
    search = pred.dec.Search(keys, vocab)
    counts, near = pred.training(
        features,
        data,
        serial,
        plain,
        paired,
        root,
        tower,
        cells,
        m,
        search,
        pred.matrix(search),
    )
    require(
        cfg["hashes"]
        == [hashlib.sha256(v.tobytes()).hexdigest() for v in (counts, near)]
        and cfg["support"] == np.unique(counts, axis=0).tolist()
    )
    support = {d: set(map(tuple, counts[:, :d])) for d in (2, 3)}
    tag = {
        "spec": digest(SPEC),
        "code": digest(Path(__file__)),
        "paired": h,
        "refs": g["refs"],
        "checker": digest(Path(__file__).with_name("check_two_totals.py")),
        "archives": {pred.STUDY: plans, grade.prior: pred.CONTROL, grade.STUDY: grades},
    }
    pop = store.old.cohort(paired, refs)

    def process(i, items, sig):
        j = i - 1
        return evaluate(
            items,
            sig,
            pop[j],
            m["bank"],
            search,
            raw[j],
            z[j].astype(float),
            counts[near[j]],
            support,
        )

    if full:
        store.old.base.check(root / STUDY, "first")
    store.stage(root, STUDY, tag, full, published, process, tables)
    if full and published:
        folder = root / grade.STUDY
        ix = store.old.bind(folder, grades)
        rows = [store.old.checked(folder, ix, i) for i in range(1, 501)]
        for name, recs in grade.tables(rows).items():
            require(
                render(recs)
                == (folder / "all" / name).read_bytes()
                == Path("reports", name).read_bytes()
            )
        print("Confirmed published grades and paths", grades, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (*pred.fit.height.ARGS, "refs"):
        p.add_argument(k, type=Path)
    for k in ("plans", "grades"):
        p.add_argument(k)
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
