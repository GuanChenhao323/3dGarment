"""How much information survives within repeated, autonomously chosen actions and roles?"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_fold_bands import ARMS
from draw_live_address import selected
from draw_port_stream import checked
from free_boundary_lengths import restore
from predict_stitch_program import digest, record_json
from score_stitch_program import parse_output
from seam_fragments import signature

from sewable.gen.stitch_program import compact

MODELS = ("base", *ARMS)
REPS = 10000


def observe(pred, draw, old, prior, grade):
    block = old["paths"]["plain"]
    k = block["owners"]["separate"]
    base = block["entries"][k]
    if not any(base["rules"]):
        return None, [], []
    t = selected(pred["plain"])
    key = (tuple(t), tuple(r[1] if r else -1 for r in base["rules"]))
    plans = []
    for m in MODELS:
        owner = draw["owners"].get(m, "base")
        choices = (base if owner == "base" else draw["entries"][owner])["rules"]
        if tuple(r[1] if r else -1 for r in choices) != key[1]:
            raise ValueError("Changed roles")
        plans.append([1 / r[2] if r else 1.0 for r in choices])
    geo = base["drawing"]["geometry"]
    q = restore(parse_output(compact(geo), "geometry")[0], **base["solution"]["step"])
    proof = prior["proof"]["late"] if k == "prior" else grade["proof"]["plain"][k]
    idx = {pair(*s[:2]): (i, s) for i, s in enumerate(geo["stitches"])}
    facts = []
    for op in proof["initial"]["ops"]:
        if op[0] != "gather":
            continue
        i, s = idx[pair(*op[1:3])]
        side = key[1][i]
        if side >= 0 and tuple(s[side]) == tuple(op[1]):
            facts.append(
                [
                    i,
                    1 / op[3],
                    q.edge(tuple(op[1])).length(),
                    int(abs(op[3] - 1.1) > 1e-6),
                ]
            )
    return key, facts, plans


def costs(group, nonmodal):
    plans = np.array([x["plans"] for x in group])
    n = len(group)
    scores = np.zeros((n, n, len(MODELS), 2))
    count = cases = 0
    for i, row in enumerate(group):
        seq = [a for a in row["facts"] if not nonmodal or a[3]]
        if not seq:
            continue
        cases += 1
        count += len(seq)
        ids, true, d, _ = np.array(seq).T
        err = abs(plans[:, :, ids.astype(int)] - true) * d
        scores[i, :, :, 0] = (err <= 3).sum(2)
        scores[i, :, :, 1] = err.sum(2)
    return scores, count, cases


def report(rows, first):
    if first:
        return {}
    groups = defaultdict(list)
    for r in rows:
        if r["plans"]:
            groups[r["group"]].append(r)
    if (
        sum(len(r["facts"]) for r in rows) != 879
        or sum(x[3] for r in rows for x in r["facts"]) != 760
    ):
        raise ValueError("Direction eligibility differs")
    result = []
    for nonmodal in (False, True):
        actual = np.zeros((len(MODELS), 2))
        expected = np.zeros_like(actual)
        draws = np.zeros((REPS, *actual.shape))
        rng = np.random.default_rng(1212)
        count = cases = blocks = sources = 0
        for g in groups.values():
            n = len(g)
            if n < 2:
                continue
            scores, num, targets = costs(g, nonmodal)
            if not num:
                continue
            i = np.arange(n)
            blocks += 1
            sources += n
            count += num
            cases += targets
            actual += scores[i, i].sum(0)
            expected += scores.sum((0, 1)) / n
            perms = rng.random((REPS, n)).argsort(1)
            draws += scores[i, perms].sum(1)
        for j, m in enumerate(MODELS):
            p = (
                1
                + (
                    abs(draws[:, j] - expected[j])
                    >= abs(actual[j] - expected[j]) - 1e-9
                ).sum(0)
            ) / (REPS + 1)
            result.append(
                {
                    "support": "val",
                    "n": len(rows),
                    "method": m,
                    "subset": "other" if nonmodal else "all",
                    "keys": len(groups),
                    "repeated": sum(len(g) > 1 for g in groups.values()),
                    "repeated_designs": sum(
                        len(g) for g in groups.values() if len(g) > 1
                    ),
                    "groups": blocks,
                    "sources": sources,
                    "designs": cases,
                    "seams": count,
                    "hits": round(actual[j, 0]),
                    "expected_hits_milli": round(expected[j, 0] * 1000),
                    "mae_um": round(actual[j, 1] * 1000 / count),
                    "expected_mae_um": round(expected[j, 1] * 1000 / count),
                    "p_hits_ppm": round(1e6 * p[0]),
                    "p_mae_ppm": round(1e6 * p[1]),
                }
            )
    return {"drawn.csv": result}


def run(pred, draw, old, prior, grade, out, first):
    roots = (pred, draw, old, prior, grade)
    names = (
        "predict_completed_pairs",
        "draw_fold_bands",
        "draw_signed_feed",
        "grade_panel_vectors",
        "grade_signed_feed",
    )
    meta, h = zip(
        *(inputs(p, "all", m) for p, m in zip(roots, names, strict=True)), strict=True
    )
    if not out.resolve().is_relative_to(Path.home().resolve()) or meta[1]["inputs"][
        2
    ] != digest(old / "all/done.json"):
        raise ValueError("Wrong archive")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    *names,
                    "free_boundary_lengths",
                    "compare_visible_repairs",
                    "score_stitch_program",
                    "draw_live_address",
                )
            ),
            "inputs": [digest(p / "all/done.json") for p in roots],
            "models": list(MODELS),
            "seed": 1212,
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    rows = []
    groups = {}
    for i in range(1, 9 if first else 501):
        f = f"case_{i:03d}.json"
        p, d, b, v, g = [checked(root, t, i) for root, t in zip(roots, h, strict=True)]
        hashes = [t[f] for t in h]
        if (
            d["input"] != [hashes[0], v["input"], hashes[2]]
            or g["input"][0] != hashes[2]
            or g["input"][2] != hashes[3]
        ):
            raise ValueError("Changed design")
        key, facts, plans = observe(p, d, b, v, g)
        row = {
            "rank": i,
            "source": stamp,
            "input": hashes,
            "group": groups.setdefault(key, len(groups)),
            "facts": facts,
            "plans": plans,
        }
        record_json(out / f, row)
        files[f] = digest(out / f)
        rows.append(row)
    finish(out, "first" if first else "all", files, report(rows, first))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("pred", "draw", "old", "prior", "grade", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
