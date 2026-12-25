"""Verify connected transfers and score list coverage with the original matcher."""

import argparse
import json
from functools import lru_cache
from pathlib import Path

from cluster_plan_rules import cluster

from experiments.structure import predict_connected_blocks as pred

old = pred.old
model = pred.model
vote = pred.inputs.vote
blocks = pred.blocks
sf = pred.sf
STUDY = "grade_connected_blocks"
PICKS = "6de7662280b7d465ad324955ca53c3fd63e8ad7cea03fd22d047f6fdf3dd8cba"
ARMS = tuple(p + k for p in ("", "shift_") for k in pred.MODES)
METRICS = ("panels", "stitches", "both", "graph", "sewn", "exact")
BUDGETS = (4, 64)


@lru_cache(maxsize=120)
def pieces(parts):
    return {
        subset: (left, right)
        for entries in blocks.split_graph(parts).values()
        for subset, left, right in entries
    }


def rebuild(host, donor, edit, mode):
    if mode == "serial":
        i, j, k = edit
        if not (
            2 <= i <= len(host) - 2
            and 2 <= j <= len(donor) - 2
            and k in (0, 1)
            and host[i][0] == donor[j][0]
        ):
            raise ValueError("Invalid serial edit")
        return blocks.layout(host[:i] + donor[j:] if k == 0 else donor[:j] + host[i:])
    h, g, perm, rot = edit
    keep = pieces(host)[tuple(h)][0]
    insert = pieces(donor)[tuple(g)][1]
    n = len(perm)
    if (
        n not in ((1,) if mode == "one" else (1, 2))
        or sorted(perm) != list(range(n))
        or n != len(rot)
        or n != len(keep.rings)
        or n != len(insert.rings)
    ):
        raise ValueError("Invalid anchors")
    offset = sum(keep.sizes)
    pairs = list(keep.links) + [(offset + i, offset + j, f) for i, j, f in insert.links]
    for j, k in enumerate(perm):
        a, b = keep.rings[j], insert.rings[k]
        if len(a) != len(b) or not 0 <= rot[j] < len(a):
            raise ValueError("Incorrect attachment count")
        for i, (u, f) in enumerate(a):
            v, t = b[(i + rot[j]) % len(a)]
            if t != f:
                raise ValueError("Inconsistent flip")
            pairs.append((u, offset + v, f))
    return keep.sizes + insert.sizes, tuple(sorted(pairs))


def score(data, target):
    p = int(len(data[0]) == len(target[0]))
    s = int(len(data[1]) == len(target[1]))
    if not p * s:
        return [p, s, 0, 0, 0, 0]
    r = old.compare(data, target)
    return [p, s, r["both"], r["incidence"], r["oriented"], r["exact"]]


def evaluate(items, sig, bank, ref):
    current, plans, picks, frontier = items
    if (
        current["input"] != sig[1]
        or picks["input"][3] != sig[1]
        or frontier["input"][:3] != picks["input"][:3]
        or set(current["outputs"]) != set(ARMS)
    ):
        raise ValueError("Different host")
    actions = plans["plans"]["joint"]["actions"]
    host = sf.split(actions)
    data = old.shape(actions)
    target = old.structure(json.loads(ref["geometry_text"]))
    baseline = score(data, target)
    prior = frontier["outputs"]["distinct"]
    if any(
        prior["items"][0][k] != x
        for k, x in zip(METRICS[1:], baseline[1:], strict=True)
    ):
        raise ValueError("Baseline drift")
    result = {}
    cache = {blocks.identity(blocks.layout(host)): baseline}
    for arm in ARMS:
        entry = current["outputs"][arm]
        shift = arm.startswith("shift_")
        ids = current["neighbors"][int(shift)]
        seen = {blocks.identity(blocks.layout(host))}
        hits = []
        if (
            len(ids) != len(set(ids))
            or len(ids) != 32
            or len(entry["items"]) > 64
            or entry["trials"] > 4096
        ):
            raise ValueError("Search changed")
        for u in entry["items"]:
            if ids[u["position"] - 1] != u["donor"]:
                raise ValueError("Wrong donor")
            source = bank[u["donor"] - 1]
            d = rebuild(host, source, u["edit"], arm.removeprefix("shift_"))
            if d != blocks.layout(sf.split(u["actions"])) or len(d[0]) > 40:
                raise ValueError("Changed edit")
            key = blocks.identity(d)
            if key in seen:
                raise ValueError("Repeated proposal")
            seen.add(key)
            if key not in cache:
                cache[key] = score(blocks.incidence(d), target)
            hits.append(cache[key])
        result[arm] = {
            "scores": hits,
            "trials": entry["trials"],
            "invalid": entry["invalid"],
            "stop": entry["stop"],
        }
    return {
        "baseline": baseline,
        "outputs": result,
        "distinct": prior["scores"]["sewn"],
        "key": plans["plans"]["joint"]["actions"],
        "unseen": frontier["unseen"],
        "novel": frontier["novel"],
    }


def summary(row, arm, budget):
    v = row["outputs"][arm]
    selected = v["scores"][:budget]
    passed = [max(t) for t in zip(row["baseline"], *selected, strict=True)]
    return {
        **dict(zip(METRICS, passed, strict=True)),
        "new_graph": passed[3] - row["baseline"][3],
        "new_sewn": passed[4] - row["baseline"][4],
        "new_exact": passed[5] - row["baseline"][5],
        "outside": passed[4] * (1 - row["distinct"]),
        "width": len(selected),
        "empty": int(not selected),
    }


def decision(t):
    a = t["novel", "two", 64]
    criteria = {
        "serial": int(a["sewn"] >= t["novel", "serial", 64]["sewn"] + 3),
        "shift": int(a["sewn"] >= t["novel", "shift_two", 64]["sewn"] + 3),
        "outside": int(a["outside"] >= 2),
        "exact": int(
            t["unseen", "two", 64]["exact"] >= t["unseen", "serial", 64]["exact"]
        ),
    }
    return {**criteria, "rank_lists": int(all(criteria.values()))}


def tables(rows):
    totals = {}
    pairs = []
    limits = []
    for g, n, prior in (
        ("all", 500, [327, 325, 316, 301, 177]),
        ("unseen", 111, [43, 41, 37, 29, 6]),
        ("novel", 42, [10, 8, 6, 4, 4]),
    ):
        seq = [r for r in rows if g == "all" or r[g]]
        if (
            len(seq) != n
            or [sum(r["baseline"][j] for r in seq) for j in range(1, 6)] != prior
        ):
            raise ValueError("Baseline population changed")
        for k in ARMS:
            hist = [r["outputs"][k] for r in seq]
            limits.append(
                {
                    "group": g,
                    "arm": k,
                    "n": n,
                    **{m: sum(v[m] for v in hist) for m in ("trials", "invalid")},
                    **{
                        m: sum(v["stop"] == m for v in hist)
                        for m in ("cap", "budget", "exhausted")
                    },
                }
            )
        for b in BUDGETS:
            bank = {k: [summary(r, k, b) for r in seq] for k in ARMS}
            for k, a in bank.items():
                totals[g, k, b] = {
                    "group": g,
                    "arm": k,
                    "budget": b,
                    "n": n,
                    **{m: sum(v[m] for v in a) for m in a[0]},
                }
            keys = [
                (k, m)
                for k in ("serial", "one", "shift_two")
                for m in ("graph", "sewn", "exact")
            ]
            delta = [
                [bank["two"][i][m] - bank[k][i][m] for k, m in keys] for i in range(n)
            ]
            stats = cluster([r["key"] for r in seq], delta)
            for (k, m), d, z in zip(keys, zip(*delta, strict=True), stats, strict=True):
                pairs.append(
                    {
                        "group": g,
                        "budget": b,
                        "control": k,
                        "metric": m,
                        "gain": d.count(1),
                        "loss": d.count(-1),
                        "plans": z["groups"],
                        "delta": z["delta_ppm"],
                        "lo": z["lo_ppm"],
                        "hi": z["hi_ppm"],
                    }
                )
    return {
        "block_scores.csv": list(totals.values()),
        "block_pairs.csv": pairs,
        "block_limits.csv": limits,
        "block_gate.csv": [decision(totals)],
    }


def run(root, data, paired, refs, archive, published):
    old.private(root)
    info = old.read(root / pred.STUDY / "protocol.json")
    if (
        info["spec"] != old.digest(pred.SPEC)
        or info["code"] != old.digest(Path(pred.__file__))
        or info["modules"][:2] != [old.digest(Path(m.__file__)) for m in (blocks, sf)]
        or info["paired"] != old.digest(paired / "paired.json")
        or info["data"] != old.digest(data / "protocol.json")
    ):
        raise ValueError("Changed inputs")
    archive_map = {
        pred.STUDY: archive,
        "plans": pred.ARCHIVE,
        vote.PRED: PICKS,
        vote.prior.STUDY: vote.BASE,
    }
    arc = [(root / k, old.bind(root / k, h)) for k, h in archive_map.items()]
    tag = {
        "code": old.digest(Path(__file__)),
        "archives": archive_map,
        "spec": info["spec"],
        "paired": info["paired"],
        "refs": old.digest(refs),
        "modules": [
            old.digest(Path(m.__file__)) for m in (pred, blocks, vote, old, model)
        ],
        "helpers": model.signature(
            (
                "score_coupled_images",
                "score_prefix_beam",
                "audit_sewn_order",
                "stitch_topology",
                "cluster_plan_rules",
                "score_anonymous_beam",
            )
        ),
    }
    out = root / STUDY
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", tag)
    if old.read(out / "protocol.json") != tag:
        raise ValueError("Protocol mismatch")
    bank = sf.corpus(data)
    cohort = old.cohort(paired, refs)
    rows = []
    lists = []
    for i, ref in enumerate(cohort, 1):
        sig = [idx[f"case_{i:03d}.json"] for _, idx in arc]
        items = [old.checked(p, idx, i) for p, idx in arc]
        lists.append(items[0]["neighbors"])
        rows.append({"rank": i, "input": sig, **evaluate(items, sig, bank, ref)})
        if i == 8:
            model.save(out, "first", rows, published)
        if i % 50 == 0:
            print(i, flush=True)
    if any(r[1] != lists[(j + 1) % 500][0] for j, r in enumerate(lists)):
        raise ValueError("Image control drift")
    model.save(out, "all", rows, published, tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "data", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("archive")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
