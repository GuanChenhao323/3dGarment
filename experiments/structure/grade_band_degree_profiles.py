"""Separate unattainable degree profiles from image-ranking errors."""

import argparse
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
from header_coverage import PLANS
from predict_stitch_program import digest, read
from scipy.optimize import linear_sum_assignment
from seam_fragments import signature

from experiments.structure import band_degree_profiles as pred

prior = pred.prior
store = pred.store
bundles = pred.base.fit.bundles
STUDY = "grade_band_degree_profiles"
SOURCES = {
    pred.STUDY: "f652a5fe5c1a0d569a01aa3b197803ec73ce808dea53f84b5be466526ef0d729",
    pred.base.STUDY: prior.CONTROL,
    "degree_selection_grade": PLANS,
}


def histogram(x):
    return tuple(sorted(d for d in x if d >= 0))


def sizes(h):
    return len(h), sum(h) // 2


def vector(g):
    masks = bundles.encode(g)
    return {k[0]: sum(v) for k, v in masks.items() if len(k) == 1}


def support(groups):
    named = [(indices, set(map(tuple, m.tolist()))) for indices, m in groups]
    pools = sorted(({histogram(r) for r in opts} for _, opts in named), key=len)

    @lru_cache(None)
    def allowed(h):
        if len(groups) == 75:
            if len(h) > 75:
                return False
            v = np.array(h + (-1,) * (75 - len(h)))
            costs = np.array([~np.isin(v, m.ravel()) for _, m in groups], dtype=int)
            i, j = linear_sum_assignment(costs)
            return bool(not costs[i, j].sum())
        return feasible(0, h)

    @lru_cache(None)
    def feasible(i, h):
        if i == len(pools) - 1:
            return h in pools[i]
        left = Counter(h)
        for part in pools[i]:
            if len(part) > len(h):
                continue
            rem = left.copy()
            for d in part:
                rem[d] -= 1
                if rem[d] < 0:
                    break
            else:
                if feasible(i + 1, tuple(sorted(rem.elements()))):
                    return True
        return False

    def test(y, h):
        exact = y is not None and all(
            tuple(y[j] for j in ids) in pool for ids, pool in named
        )
        loose = exact or allowed(h)
        if exact and histogram(y) != h:
            raise ValueError("Different degrees")
        return int(exact), int(loose)

    return test


def evaluate(vectors, y, h, check):
    named, anon = check(y, h)
    if not 1 <= len(vectors) <= 4 or len(set(map(tuple, vectors))) != len(vectors):
        raise ValueError("Shortlist")
    for v in vectors:
        if (
            sum(histogram(v)) % 2
            or sum(histogram(v)) <= 0
            or not check(v, histogram(v))[0]
        ):
            raise ValueError("Broken degree choice")
    m = [histogram(v) for v in vectors]
    out = {"possible": anon, "possible_named": named}
    for k, n in (("one", 1), ("four", 4)):
        out[k + "_both"] = int(any(sizes(x) == sizes(h) for x in m[:n]))
        out[k + "_hist"] = int(h in m[:n])
        out[k + "_named"] = int(y in vectors[:n])
    if out["four_hist"] > anon or out["four_named"] > named:
        raise ValueError("Contradicted support")
    return out


def tables(rows):
    t = []
    pairs = []
    for group, n in (("all", 500), ("unseen", 111), ("novel", 42), ("missing", 26)):
        sub = [r for r in rows if group == "all" or r[group]]
        if len(sub) != n:
            raise ValueError("Subset")
        for k in rows[0]["scores"]:
            t.append(
                {
                    "group": group,
                    "method": k,
                    "n": n,
                    **{
                        m: sum(r["scores"][k][m] for r in sub)
                        for m in rows[0]["scores"][k]
                    },
                    "height_hist": sum(r["height"] for r in sub),
                    "new_vs_height": sum(
                        r["scores"][k]["four_hist"] and not r["height"] for r in sub
                    ),
                }
            )
        for k in ("split", "random4", "slot"):
            for m in ("possible", "one_hist", "four_hist", "four_named"):
                d = [r["scores"]["four"][m] - r["scores"][k][m] for r in sub]
                pairs.append(
                    {
                        "group": group,
                        "control": k,
                        "metric": m,
                        "gain": d.count(1),
                        "loss": d.count(-1),
                    }
                )
    by = {(r["group"], r["method"]): r for r in t}
    gate = int(
        by["novel", "four"]["four_hist"] >= by["novel", "split"]["four_hist"] + 4
        and by["all", "four"]["one_hist"] >= by["all", "split"]["one_hist"]
    )
    return {
        "band_profile_scores.csv": t,
        "band_profile_pairs.csv": pairs,
        "band_profile_gate.csv": [{"constrain": gate}],
    }


def run(root, paired, full, published):
    cfg = read(root / pred.STUDY / "protocol.json")
    if (
        cfg["code"] != digest(Path(pred.__file__))
        or cfg["spec"] != digest(pred.SPEC)
        or cfg["paired"] != digest(paired / "paired.json")
        or cfg["paired"]
        != read(root / "degree_selection_grade/protocol.json")["paired"]
    ):
        raise ValueError("Changed programs")
    slots = cfg["slots"]

    def rows(split):
        path = paired / f"geometry.{split}.jsonl"
        if digest(path) != read(paired / "paired.json")[split]["geometry"]["sha256"]:
            raise ValueError("Changed split")
        for x in bundles.records(path):
            if x["split"] != split:
                raise ValueError("Wrong row")
            yield vector(json.loads(bundles.target_of(x)))

    train = np.array([[r.get(s, -1) for s in slots] for r in rows("train")])
    if train.shape != (10000, 75) or np.maximum(0, train).sum() != 603324:
        raise ValueError("Labels")
    valid = list(rows("val"))
    groups = pred.regions(np.array(cfg["bands"]))
    tests = {k: support(pred.blocks(train, t)) for k, t in groups.items()}
    region = read(root / "regional_fit/all/done.json")
    if digest(root / "regional_fit/all/done.json") != pred.base.fit.FIT:
        raise ValueError("Vocabulary drift")

    def process(i, items, sig):
        bank, raw, grade = items
        ref = valid[i - 1]
        y = [ref.get(s, -1) for s in slots] if set(ref) <= set(slots) else None
        h = histogram(ref.values())
        plan = raw["plans"]["height"]
        old = histogram(
            sum(region["vocab"][j][z])
            for j, z in enumerate(plan["picks"])
            if j < len(slots) and z
        )
        if (
            sizes(old) != tuple(prior.counts(plan))
            or int(sizes(old) == sizes(h)) != grade["outputs"]["height"]["both"]
            or (grade["outputs"]["height"]["incidence"] and old != h)
        ):
            raise ValueError("Changed baseline")
        return {
            "height": int(h == old),
            "unseen": grade["unseen"],
            "novel": grade["novel"],
            "missing": int(
                grade["novel"] and not grade["outputs"]["union"]["stitches"]
            ),
            "scores": {
                k: evaluate(bank["proposals"][k], y, h, fn) for k, fn in tests.items()
            },
        }

    tag = {
        "code": digest(Path(__file__)),
        "spec": cfg["spec"],
        "archives": SOURCES,
        "paired": cfg["paired"],
        "modules": [digest(Path(m.__file__)) for m in (pred, prior, store)],
        "helpers": signature(("header_coverage", "boundary_bundles")),
    }
    if full:
        store.old.base.check(root / STUDY, "first")
    store.stage(root, STUDY, tag, full, published, process, tables)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired"):
        cli.add_argument(k, type=Path)
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
