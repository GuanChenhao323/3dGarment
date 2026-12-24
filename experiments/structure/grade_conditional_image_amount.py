"""Evaluate only the amount on fixed addresses after sealing all prediction rows."""

import argparse
import math
from pathlib import Path

import numpy as np

from experiments.structure import conditional_image_amount as fit
from experiments.structure import gather_separation as sep
from experiments.structure import pair_magnitude as src

old = src.old
model = src.model
prior = src.prior
ARMS = fit.ARMS
STUDY = "grade_conditional_image_amount"
OBS = ("geometry", "rotated", "original", "lookup", "fixed")


def error(guess, r, y):
    if r <= 1 or y < 0 or not all(math.isfinite(v) for v in (guess, r, y)):
        raise ValueError("Bad reference")
    return abs(guess - r) * y / r


def verify(q, entry):
    expected = [(i, c) for i, c in enumerate(entry["rules"]) if c]
    for (j, c), record in zip(expected, q, strict=True):
        vals = record["values"]
        if (j, c) != (record["stitch"], ["gather", record["side"], vals["original"]]):
            raise ValueError("Changed site or command")
        if (
            vals["fixed"] != 1.1
            or set(vals) != set(ARMS)
            or not all(1.1 <= v <= 3 for v in vals.values())
        ):
            raise ValueError("Bad candidates")
        n = record["n"]
        if not 0 <= n <= 64 or (
            n < 8
            and any(
                vals[m] != vals["original"] for m in ("geometry", "rotated", "image")
            )
        ):
            raise ValueError("Wrong fallback")


def evaluate(items, sig, ref):
    _, raw, loc, group, draw = items
    if (
        draw["input"] != sig[:2]
        or raw["input"] != sig[0]
        or group["input"][0] != sig[2]
        or group["input"][2] != sig[1]
    ):
        raise ValueError("Different parents")
    item = raw["drawings"][raw["owners"]["joint"]]["entries"]["separate"]
    q = draw["pred"]
    verify(q, item)
    gt, decl = src.base.reference(ref)
    truth = src.base.expected(gt, decl)
    pairs = [(r, y) for k, _, r, y in truth.values() if k == "gather"]
    if sep.demand(pairs) != group["group"] or bool(loc["scores"]) != bool(
        group["order"]
    ):
        raise ValueError("Group changed")
    z = {
        "key": loc["key"],
        "novel": loc["novel"],
        "unseen": loc["unseen"],
        "separated": int(group["group"] == "separated"),
        "order": group["order"],
        "directed": group["sides"],
        "target": len(pairs),
        "requests": len(q),
        "supported": sum(t["n"] >= 8 for t in q),
        "matched": 0,
        "usable": 0,
        "scores": {},
    }
    values = {a: [] for a in ARMS}
    if group["order"]:
        m = {tuple(a): tuple(b) for a, b in loc["addresses"]}
        links = item["drawing"]["geometry"]["stitches"]
        for t in q:
            a, b, _ = links[t["stitch"]]
            u, v = m[tuple(a)], m[tuple(b)]
            k, donor, r, y = truth[src.base.pair(u, v)]
            if k != "gather" or donor != (u, v)[t["side"]]:
                continue
            z["matched"] += 1
            z["usable"] += int(t["n"] >= 8)
            for key, g in t["values"].items():
                values[key].append(error(g, r, y))
    if bool(group["sides"]) != bool(
        z["order"] and z["matched"] == len(q) == len(pairs)
    ):
        raise ValueError("Wrong directed group")
    for a, e in values.items():
        hits = sum(v <= 3 for v in e)
        z["scores"][a] = {
            "hits": hits,
            "complete": int(z["directed"] and hits == len(pairs)),
            "mean": math.fsum(e) / len(e) if e else None,
        }
    if z["scores"]["original"]["complete"] != group["amounts"]:
        raise ValueError("Original failed replay")
    return z


def decide(results, totals):
    tests = {k: int(results[k] < 0) for k in ("geometry", "rotated")}
    sep_counts = totals["separated"]
    tests["separated"] = int(sep_counts["image"] > max(sep_counts[k] for k in OBS))
    tests["all"] = int(totals["all"]["image"] >= totals["all"]["original"])
    return {
        **tests,
        "signal": tests["geometry"] * tests["rotated"],
        "execute": int(all(tests.values())),
    }


def tables(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)):
        raise ValueError("Wrong population")
    sums = []
    totals = {}
    for group, n, valid, directed in (
        ("all", 500, 301, 212),
        ("separated", 296, 143, 70),
        ("unseen", 111, 29, 7),
        ("novel", 42, 4, 0),
    ):
        s = [r for r in rows if group == "all" or r[group]]
        meta = {
            k: sum(r[k] for r in s)
            for k in (
                "order",
                "directed",
                "target",
                "requests",
                "supported",
                "matched",
                "usable",
            )
        }
        if (len(s), meta["order"], meta["directed"]) != (n, valid, directed):
            raise ValueError("Cover")
        totals[group] = {}
        for a in ARMS:
            v = [r["scores"][a] for r in s]
            totals[group][a] = sum(t["complete"] for t in v)
            sums.append(
                {
                    "group": group,
                    "n": n,
                    "arm": a,
                    **meta,
                    "hits": sum(t["hits"] for t in v),
                    "complete": totals[group][a],
                    "gain": sum(
                        t["complete"] > r["scores"]["original"]["complete"]
                        for t, r in zip(v, s, strict=True)
                    ),
                    "loss": sum(
                        t["complete"] < r["scores"]["original"]["complete"]
                        for t, r in zip(v, s, strict=True)
                    ),
                }
            )
    sample = [r for r in rows if r["separated"] and r["directed"]]
    errors = np.array(
        [[r["scores"][a]["mean"] for a in ("image", *OBS)] for r in sample], dtype=float
    )
    if len(sample) != 70 or not np.isfinite(errors).all():
        raise ValueError("Primary errors")
    contrasts = errors[:, :1] - errors[:, 1:]
    image = prior.interval(contrasts)
    orders = prior.cluster([r["key"] for r in sample], contrasts.tolist())
    effects = []
    upper = {}
    for j, (a, (mean, lo, hi), z) in enumerate(zip(OBS, image, orders, strict=True)):
        if z["delta_ppm"] != mean:
            raise ValueError("Mismatched paired mean")
        upper[a] = max(z["hi_ppm"], int(mean))
        effects.append(
            {
                "control": a,
                "n": len(sample),
                "seams": sum(r["target"] for r in sample),
                "supported": sum(r["usable"] for r in sample),
                "image_mm": format(errors[:, 0].mean(), ".8f"),
                "control_mm": format(errors[:, j + 1].mean(), ".8f"),
                "better": int((contrasts[:, j] < 0).sum()),
                "worse": int((contrasts[:, j] > 0).sum()),
                "delta_nm": int(mean),
                "lo_nm": int(lo),
                "hi_nm": int(hi),
                "orders": z["groups"],
                "cluster_lo_nm": z["lo_ppm"],
                "cluster_hi_nm": z["hi_ppm"],
            }
        )
    return {
        "conditional_amount_counts.csv": sums,
        "conditional_amount_errors.csv": effects,
        "conditional_amount_gate.csv": [decide(upper, totals)],
    }


def run(root, paired, refs, archive, published):
    old.private(root)
    folder = fit.STUDY + "/full"
    sources = {**src.ARCHIVES, folder: archive}
    arc = [(root / k, old.bind(root / k, h)) for k, h in sources.items()]
    pred = old.read(root / folder / "protocol.json")
    tag = old.read(root / prior.STUDY / "protocol.json")
    if (
        pred["code"] != old.digest(Path(fit.__file__))
        or pred["spec"] != old.digest(fit.SPEC)
        or pred["paired"] != tag["paired"]
        or tag["paired"] != old.digest(paired / "paired.json")
        or tag["refs"] != old.digest(refs)
    ):
        raise ValueError("Changed source")
    cohort = old.cohort(paired, refs)
    out = root / STUDY
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": pred["spec"],
        "archives": sources,
        "paired": tag["paired"],
        "refs": tag["refs"],
        "modules": [
            old.digest(Path(m.__file__))
            for m in (model, old, src, prior, src.base, sep)
        ],
        "helpers": model.signature(
            ("cluster_plan_rules", "summarize_visual_mates", "score_rule_recovery")
        ),
    }
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Protocol mismatch")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            sig = [idx[f"case_{i:03d}.json"] for _, idx in arc]
            items = [old.checked(p, idx, i) for p, idx in arc]
            z = evaluate(items, sig, cohort[i - 1])
            rows.append({"rank": i, "input": sig, **z})
            if i % 100 == 0:
                print(i, flush=True)
        model.save(out, part, rows, published, tables(rows) if n == 500 else None)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "paired", "refs"):
        p.add_argument(name, type=Path)
    p.add_argument("archive")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
