"""Rank whole training garments under correct images, wrong images and supplied arc totals."""

import argparse
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from fit_gather_vectors import load
from grade_gather_vectors import BANK, CROSS, PRED, SEAL, assignment, fits
from paired_program_peers import DEVELOPMENT, archive
from predict_gather_vectors import common, index, length_log
from predict_stitch_program import digest
from project_stitch_addresses import answers
from seam_fragments import signature
from visual_gather_votes import FEATURES, features

PREV = "ba6d319dc5c1472992506051c999994f23a45cb7e443d2e6f1d91d1cbbdafe39"
PLAN = Path("docs/gather-retrieval.md")


def ranks(scores, good):
    # Stable descending order. Count entries before the best positive.
    if not good.any():
        return np.full(scores.shape[1], len(good) + 1)
    ids = np.flatnonzero(good)
    j = ids[scores[ids].argmax(0)]
    best = scores[j, np.arange(scores.shape[1])]
    return 1 + (
        (scores > best) | ((scores == best) & (np.arange(len(good))[:, None] < j))
    ).sum(0)


def chance(n, h, k):
    return 1 - float(np.prod([max(0, n - h - j) / (n - j) for j in range(k)]))


def diagnose(i, groups, ops, maps, table, x, q, old):
    ids = common(groups, table)
    n = len(ids)
    if n != old["common"] or n < 10:
        raise ValueError("Insufficient support")
    sample = np.array([[table[tuple(g["key"])][j] for g in groups] for j in ids])
    gen = np.array([[g["d"], g["r"]] for g in groups])
    dist = length_log(sample[:, :, 1:], gen).mean(1)
    ref = []
    hit = []
    for a in maps:
        if any(z["kind"] == "ease" and not z["original"] for z in a):
            continue
        req = assignment(groups, ops, a)
        ok = np.array(
            [
                all(
                    fits(z, t) for t, items in zip(row, req, strict=True) for z in items
                )
                for row in sample[:, :, 0]
            ]
        )
        hit.append(ok)
        gt = np.array([[sum(z[k] for z in items) for k in ("x", "y")] for items in req])
        proxy = length_log(sample[:, :, 1:], gt).mean(1)
        ref.append(int(ranks(proxy[:, None], ok)[0]))
    if max(int(z.sum()) for z in hit) != old["tuples"]:
        raise ValueError("Changed compatibility")
    good = np.any(hit, axis=0)
    sim = x[ids] @ q.T
    visual = (sim - sim.mean(0)) / sim.std(0).clip(0.01)
    pos = {
        "length": int(ranks(dist[:, None], good)[0]),
        "reference_best": min(ref),
        "reference_worst": max(ref),
    }
    wrong = {}
    for name, s in (("visual", visual), ("joint", visual + dist[:, None])):
        r = ranks(s, good)
        pos[name] = int(r[i - 1])
        pos["shift_" + name] = int(r[(i - 1 + 250) % 500])
        wrong[name] = int((np.delete(r, i - 1) <= 10).sum())
    return {"n": n, "hits": int(good.sum()), "rank": pos, "wrong": wrong}


def tables(rows):
    pool = [r["audit"] for r in rows if r["audit"]]
    covered = sum(p["hits"] > 0 for p in pool)
    if len(pool) != 45 or covered != 30:
        raise ValueError("Cohort mismatch")
    totals = []
    top = {}
    for m in sorted(pool[0]["rank"]):
        k = np.array([p["rank"][m] for p in pool])
        top[m] = (k <= 10).astype(float)
        actual = [p["rank"][m] for p in pool if p["rank"][m] <= p["n"]]
        totals.append(
            {
                "method": m,
                "n": len(pool),
                "retrievable": len(actual),
                "median_on_hit": float(np.median(actual)) if actual else "",
                **{"top" + str(j): int(sum(k <= j)) for j in (1, 5, 10)},
            }
        )
    totals.append(
        {
            "method": "random",
            "n": len(pool),
            "retrievable": covered,
            "median_on_hit": "",
            **{
                "top" + str(j): round(
                    sum(chance(p["n"], p["hits"], j) for p in pool), 5
                )
                for j in (1, 5, 10)
            },
        }
    )
    weights = np.random.default_rng(1212).multinomial(
        45, np.full(45, 1 / 45), size=10000
    )
    effects = []
    for name in ("visual", "joint", "reference_best", "reference_worst"):
        image = name in ("visual", "joint")
        base = (
            np.array([p["wrong"][name] / 499 for p in pool]) if image else top["length"]
        )
        d = top[name] - base
        lo, hi = np.percentile(weights @ d, [2.5, 97.5])
        effects.append(
            {
                "method": name,
                "control": "wrong_images" if image else "length",
                "hits": int(top[name].sum()),
                "base": round(float(base.sum()), 5),
                "delta": round(float(d.sum()), 5),
                "lo": round(float(lo), 5),
                "hi": round(float(hi), 5),
                "advance": int(
                    d.sum() >= 5 and (lo > 0 if image else name == "reference_worst")
                ),
            }
        )
    return {"vecrank_summary.csv": totals, "vecrank_pairs.csv": effects}


def run(data, features_path, val, root, first, published):
    paths = [
        ("vector_predictions", "predict_gather_vectors", PRED),
        ("vector_scores", "grade_gather_vectors", PREV),
        ("gather_witnesses", "enumerate_gather_witnesses", SEAL),
        ("cycle_amounts", "predict_cycle_amounts", CROSS),
    ]
    sources = []
    for folder, script, seal in paths:
        path = root / folder
        if digest(path / "all/done.json") != seal:
            raise ValueError("Changed archive")
        sources.append((path, inputs(path, "all", script)[1]))
    cases, _, seal = answers(val.parent / "paired", val, False)
    if seal != DEVELOPMENT or digest(root / "vector_fit/all/done.json") != BANK:
        raise ValueError("Changed data")
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "plan": digest(PLAN),
        "bank": BANK,
        "feature": FEATURES,
        "val": seal,
        "helpers": signature(
            (
                "predict_gather_vectors",
                "grade_gather_vectors",
                "paired_program_peers",
                "visual_gather_votes",
                "project_stitch_addresses",
                "draw_port_stream",
                "fit_gather_vectors",
            )
        ),
    }
    stamp["sources"] = [list(p) for p in paths]
    out = root / "vector_rank"

    def sig(name):
        return [s[name] for _, s in sources]

    if published:
        record, idx = inputs(out, "all", Path(__file__).stem)
        rows = [checked(out, idx, i) for i in range(1, 501)]
        if record != stamp or any(
            r["input"] != sig(f"case_{i:03d}.json") for i, r in enumerate(rows, 1)
        ):
            raise ValueError("Wrong archive")
        for k, v in tables(rows).items():
            if (
                render(v) != (out / "all" / k).read_bytes()
                or render(v) != (Path("reports") / k).read_bytes()
            ):
                raise ValueError("Changed table")
        print("Reproduced gather ranking results")
        return
    table = index(load(data, root), cases)
    x, q = features(features_path)

    def one(i, name):
        old = checked(*sources[1], i)
        hashes = sig(name)
        audit = None
        if (
            old["input"][0] != hashes[0]
            or old["input"][1] != hashes[3]
            or old["input"][3] != hashes[2]
        ):
            raise ValueError("Rank mismatch")
        if old["eligible"] and not old["scores"]["contour"]["sewn"]:
            p = checked(*sources[0], i)
            w = checked(*sources[2], i)
            c = checked(*sources[3], i)
            if p["design"] != cases[i - 1]["design_id"]:
                raise ValueError("Wrong design")
            audit = diagnose(
                i,
                p["plan"]["groups"],
                c["geometry"]["shape"]["contour"],
                w["maps"]["shape"],
                table,
                x,
                q,
                old,
            )
        return {"input": hashes, "audit": audit}

    rows = archive(out, stamp, first, one, tables)
    folder = out / ("first" if first else "all")
    for k in sorted(folder.glob("*.csv")):
        print(k.name, digest(k))
    print(sum(bool(r["audit"]) for r in rows), digest(folder / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "features_path", "val", "root"):
        p.add_argument(k, type=Path)
    flags = p.add_mutually_exclusive_group()
    flags.add_argument("--first", action="store_true")
    flags.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
