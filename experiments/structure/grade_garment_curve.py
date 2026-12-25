"""Replay sealed garment curves on the signed transfer and check knot feasibility."""

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from cluster_plan_rules import cluster
from scipy.optimize import linprog

from experiments.structure import amount_order_test as prior
from experiments.structure import predict_garment_curve as pred

old = prior.old
model = prior.model
src = pred.src
ARMS = pred.ARMS
STUDY = "grade_garment_curve"
BASE = "843981533686d1137a9f521e47c6db3990d8b8d0addc2c47f95720066dd3ca71"


def witness(data):
    # The nine variables are the left value and eight positive increments.
    mat = []
    limits = []
    for b, lo, hi in data:
        w = [1.0] + [min(1.0, max(0.0, b / 16 - i)) for i in range(8)]
        for sign, r in ((-1, float(lo)), (1, float(hi))):
            if (sign < 0 and r <= 1.1) or (sign > 0 and r >= 3):
                continue
            t = (1 - 1 / r - src.LOW) / (src.HIGH - src.LOW)
            mat.append([sign * x for x in w] + [1.0])
            limits.append(sign * t)
    bounds = [(-0.25 + 1e-6, 0.25 - 1e-6)] + [
        (math.exp(-2) / 8 + 1e-6, math.exp(2) / 8 - 1e-6)
    ] * 8
    if not mat:
        return [i / 8 for i in range(9)]
    res = linprog(
        [0.0] * 9 + [-1.0],
        A_ub=mat,
        b_ub=limits,
        bounds=[*bounds, (0.0, 1.0)],
        method="highs",
        options={"threads": 1},
    )
    if res.status == 2:
        return None
    if not res.success:
        raise ValueError("Unresolved linear program")
    p = np.cumsum(res.x[:9])
    if abs(p[0]) >= 0.25 or not all(
        math.exp(-2) / 8 < v < math.exp(2) / 8 for v in np.diff(p)
    ):
        raise ValueError("Invalid increments")
    return p.tolist()


def fit_possible(record, target, proposal):
    rows = list(prior.requests(record).values())
    knots = witness(rows)
    if knots is None:
        return None
    raw = [math.atanh(knots[0] / 0.25)] + [
        math.atanh(math.log(8 * w) / 2) for w in np.diff(knots)
    ]
    checked = pred.fit.knots(torch.tensor([raw], dtype=torch.float32))[0].tolist()
    pts = {k: [checked] * len(rows) for k in pred.fit.ARMS}
    candidate = pred.decisions(proposal, pts)["garment"]
    if not prior.cross.recover(target, candidate)["amounts"]:
        raise ValueError("Float witness failed the independent amount check")
    return raw


def evaluate(items, sig):
    prediction, record, proposal, mask, demand = items
    if (
        mask["input"][4] != sig[4]
        or record["input"][1] != sig[2]
        or record["input"][3] != sig[3]
        or prediction["input"] != sig[2]
        or record["group"] != mask["sources"]
        or record["separated"] != mask["separated"]
    ):
        raise ValueError("Pairing drift")
    codes = pred.decisions(proposal, prediction["points"])
    if codes != prediction["decisions"]:
        raise ValueError("Decision drift")
    target = mask["target"]
    ok = record["scores"]["original"]
    directed = bool(record["separated"] and ok["sides"])
    successes = {}
    errors = {}
    if directed:
        data = list(prior.requests(record).values())
        monotone = prior.curve(data) is not None
        proof = fit_possible(record, target, proposal) if monotone else None
    for k, c in codes.items():
        grade = prior.cross.recover(target, c)
        if any(grade[m] != ok[m] for m in ("count", "sites", "sides")) or (
            k == "original" and grade != ok
        ):
            raise ValueError("Changed sites")
        successes[k] = grade["amounts"]
        if directed:
            e = [abs(c[j][2] - r) * y / r for j, _, r, y in target]
            if grade["amounts"] != int(max(e) <= 3):
                raise ValueError("Threshold drift")
            errors[k] = e
            if k != "edge" and grade["amounts"] and not monotone:
                raise ValueError("Violates monotone bound")
    return {
        "key": record["group"][0],
        "gathers": int(demand["group"] != "none"),
        **{k: mask[k] for k in ("separated", "unseen", "novel")},
        "success": successes,
        "errors": errors,
        "requests": sum(bool(z) for z in codes["original"]),
        "monotone": int(directed and monotone),
        "proof": proof if directed else None,
    }


def decision(grades):
    a = grades["separated"]
    good = {
        "gain": int(a["garment"] - a["original"] >= 5),
        "controls": int(
            all(a["garment"] > a[k] for k in ("edge", "hidden", "shuffle"))
        ),
        "total": int(grades["all"]["garment"] >= grades["all"]["original"]),
    }
    return {**good, "advance": int(all(good.values()))}


def tables(rows):
    scores = []
    pairs = []
    groups = {}
    for group, n, b in (
        ("all", 500, 144),
        ("gathers", 338, 28),
        ("separated", 296, 2),
        ("unseen", 111, 4),
        ("novel", 42, 0),
    ):
        seq = [r for r in rows if group == "all" or r[group]]
        totals = {k: sum(r["success"][k] for r in seq) for k in ARMS}
        if len(seq) != n or totals["original"] != b:
            raise ValueError("Population drift")
        groups[group] = totals
        scores.append({"group": group, "n": n, **totals})
        changes = [
            [r["success"]["garment"] - r["success"][k] for k in ARMS[:-1]] for r in seq
        ]
        stats = cluster([r["key"] for r in seq], changes)
        for k, d, t in zip(ARMS[:-1], zip(*changes, strict=True), stats, strict=True):
            pairs.append(
                {
                    "group": group,
                    "control": k,
                    "gain": d.count(1),
                    "loss": d.count(-1),
                    "plans": t["groups"],
                    "delta": t["delta_ppm"],
                    "lo": t["lo_ppm"],
                    "hi": t["hi_ppm"],
                }
            )
    subset = [r for r in rows if r["errors"]]
    if (
        len(subset) != 70
        or sum(r["monotone"] for r in subset) != 51
        or sum(r["requests"] for r in rows) != 2477
    ):
        raise ValueError("Different directed subset")
    errs = []
    for k in ARMS:
        e = [r["errors"][k] for r in subset]
        n = sum(map(len, e))
        hit = sum(v <= 3 for z in e for v in z)
        if n != 374 or (k == "original" and hit != 72):
            raise ValueError("Seam drift")
        errs.append(
            {
                "arm": k,
                "n": n,
                "hit": hit,
                "designs": len(e),
                "error_um": round(1000 * np.mean([np.mean(v) for v in e])),
            }
        )
    verdict = decision(groups)
    verdict.update(
        {
            "monotone": sum(r["monotone"] for r in subset),
            "witnesses": sum(r["proof"] is not None for r in subset),
        }
    )
    return {
        "garment_curve_scores.csv": scores,
        "garment_curve_pairs.csv": pairs,
        "garment_curve_errors.csv": errs,
        "garment_curve_gate.csv": [verdict],
    }


def run(root, archive, published):
    old.private(root)
    p = old.read(root / pred.STUDY / "protocol.json")
    if (
        p["code"] != old.digest(Path(pred.__file__))
        or p["spec"] != old.digest(pred.fit.SPEC)
        or p["archive"] != prior.ARCHIVES[src.STUDY]
    ):
        raise ValueError("Prediction drift")
    mask = prior.cross
    sources = {
        pred.STUDY: archive,
        prior.STUDY: BASE,
        src.STUDY: p["archive"],
        mask.STUDY: prior.ARCHIVES[mask.STUDY],
        mask.sep.STUDY: mask.ARCHIVES[mask.sep.STUDY],
    }
    arc = [(root / k, old.bind(root / k, h)) for k, h in sources.items()]
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": p["spec"],
        "archives": sources,
        "modules": [
            old.digest(Path(m.__file__))
            for m in (prior, pred, pred.fit, src, mask, model, old)
        ],
        "helpers": model.signature(("cluster_plan_rules", "train_signed_feed")),
    }
    out = root / STUDY
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Protocol changed")
    rows = []
    for i in range(1, 501):
        sig = [idx[f"case_{i:03d}.json"] for _, idx in arc]
        items = [old.checked(p, idx, i) for p, idx in arc]
        if any(r["rank"] != i for r in items):
            raise ValueError("Rank drift")
        rows.append({"rank": i, "input": sig, **evaluate(items, sig)})
        if i == 8:
            model.save(out, "first", rows, published)
    model.save(out, "all", rows, published, tables(rows))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("archive")
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
