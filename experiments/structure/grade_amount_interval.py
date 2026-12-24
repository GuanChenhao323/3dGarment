"""Check each learned mixture at the frozen preconstruction correspondence."""

import argparse
import math
from pathlib import Path

import numpy as np

from experiments.structure import amount_stratum as direction
from experiments.structure import grade_conditional_image_amount as previous
from experiments.structure import predict_amount_interval as pred

old = pred.old
model = pred.model
src = previous.src
prior = src.prior
STUDY = "grade_amount_interval"
ARMS = pred.ARMS
OBS = tuple(a for a in ARMS if a != "tolerance6")


def evaluate(items, sig, ref):
    raw, loc, group, mag, bound, outputs = items
    if (
        outputs["input"][0] != sig[0]
        or mag["input"][1:] != sig[:3]
        or bound["input"][:4] != sig[:4]
        or bound["input"][4:6] != outputs["input"][1:]
    ):
        raise ValueError("Wrong prediction inputs")
    entry = raw["drawings"][raw["owners"]["joint"]]["entries"]["separate"]
    q = outputs["pred"]
    links = entry["drawing"]["geometry"]["stitches"]
    if [t["stitch"] for t in q] != [i for i, c in enumerate(entry["rules"]) if c]:
        raise ValueError("Changed seam positions")
    z = {
        "key": loc["key"],
        "novel": loc["novel"],
        "unseen": loc["unseen"],
        "separated": int(group["group"] == "separated"),
        "order": group["order"],
        "directed": group["sides"],
        "gain": bound["gain"],
        "scores": {},
    }
    gt, decl = src.base.reference(ref)
    truth = src.base.expected(gt, decl)
    target = sum(k == "gather" for k, *_ in truth.values())
    mapped = {tuple(a): tuple(b) for a, b in loc["addresses"]} if z["order"] else {}
    errors = {a: [] for a in ARMS}
    for t in q:
        j = t["stitch"]
        values = t["values"]
        if (
            set(values) != set(ARMS)
            or entry["rules"][j] != ["gather", t["side"], values["original"]]
            or not all(1.1 <= v <= 3.0 for v in values.values())
        ):
            raise ValueError("Changed proposal")
        if not mapped:
            continue
        u, v = (mapped[tuple(links[j][a])] for a in (t["side"], 1 - t["side"]))
        k, d, r, y = truth[src.base.pair(u, v)]
        if k != "gather" or u != d:
            continue
        for name, g in values.items():
            errors[name].append(previous.error(g, r, y))
    z["matched"] = len(errors["original"])
    if bool(z["directed"]) != bool(z["order"] and target == z["matched"] == len(q)):
        raise ValueError("Wrong directed set")
    for k, es in errors.items():
        hits = sum(e <= 3 for e in es)
        complete = int(z["directed"] and hits == target)
        bank = "base" if k.endswith("4") else "full"
        if complete > bound[bank]["interval"]:
            raise ValueError("Exceeded interval bound")
        z["scores"][k] = {
            "hits": hits,
            "complete": complete,
            "mean": math.fsum(es) / len(es) if es else None,
        }
    if z["scores"]["original"]["complete"] != group["amounts"]:
        raise ValueError("Baseline changed")
    return z


def decision(t):
    s = t["separated"]
    n = t["all"]
    k = "tolerance6"
    tests = {
        "minimum": int(s[k] >= 5),
        "comparisons": int(
            all(s[k] > s[a] for a in ("original", "uniform", "mean4", "mean6"))
        ),
        "match4": int(s[k] >= s["tolerance4"]),
        "retain": int(n[k] >= 144),
    }
    return {
        **tests,
        "execute": int(all(tests.values())),
        "image_edge": int(s[k] > s["tolerance4"] and n[k] >= n["tolerance4"]),
    }


def intervals(rows, delta, g, label):
    if not np.isfinite(delta).all():
        raise ValueError("Missing difference")
    order = prior.cluster([r["key"] for r in rows], delta.tolist())
    for j, (a, (mean, lo, hi), v) in enumerate(
        zip(OBS, prior.interval(delta), order, strict=True)
    ):
        if mean != v["delta_ppm"]:
            raise ValueError("Pair drift")
        yield {
            "group": g,
            "metric": label,
            "control": a,
            "n": len(rows),
            "higher": int((delta[:, j] > 0).sum()),
            "lower": int((delta[:, j] < 0).sum()),
            "delta": int(mean),
            "lo": int(lo),
            "hi": int(hi),
            "orders": v["groups"],
            "cluster_lo": v["lo_ppm"],
            "cluster_hi": v["hi_ppm"],
        }


def tables(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)):
        raise ValueError("Cohort")
    totals = []
    sums = {}
    effects = []
    for group, n, valid, directed in (
        ("all", 500, 301, 212),
        ("separated", 296, 143, 70),
        ("unseen", 111, 29, 7),
        ("novel", 42, 4, 0),
        ("gain", 13, 13, 13),
    ):
        s = [r for r in rows if group == "all" or r[group]]
        if (len(s), sum(r["order"] for r in s), sum(r["directed"] for r in s)) != (
            n,
            valid,
            directed,
        ):
            raise ValueError("Stratum")
        sums[group] = {}
        for k in ARMS:
            scores = [r["scores"][k] for r in s]
            total = sum(t["complete"] for t in scores)
            sums[group][k] = total
            totals.append(
                {
                    "group": group,
                    "arm": k,
                    "n": n,
                    "order": valid,
                    "directed": directed,
                    "matched": sum(r["matched"] for r in s),
                    "hits": sum(v["hits"] for v in scores),
                    "complete": total,
                    "gain": sum(
                        v["complete"] > r["scores"]["original"]["complete"]
                        for v, r in zip(scores, s, strict=True)
                    ),
                    "loss": sum(
                        v["complete"] < r["scores"]["original"]["complete"]
                        for v, r in zip(scores, s, strict=True)
                    ),
                }
            )
        if group != "gain":
            dif = np.array(
                [
                    [
                        r["scores"]["tolerance6"]["complete"]
                        - r["scores"][k]["complete"]
                        for k in OBS
                    ]
                    for r in s
                ]
            )
            effects.extend(intervals(s, dif, group, "complete"))
    sample = [r for r in rows if r["separated"] and r["directed"]]
    e = np.array(
        [[r["scores"][k]["mean"] for k in ("tolerance6", *OBS)] for r in sample],
        dtype=float,
    )
    effects.extend(intervals(sample, e[:, :1] - e[:, 1:], "directed", "error_mm"))
    errors = [
        {"arm": k, "n": len(sample), "mean_mm": format(e[:, j].mean(), ".8f")}
        for j, k in enumerate(("tolerance6", *OBS))
    ]
    return {
        "amount_interval_counts.csv": totals,
        "amount_interval_errors.csv": errors,
        "amount_interval_effects.csv": effects,
        "amount_interval_gate.csv": [decision(sums)],
    }


def run(root, paired, refs, archive, published):
    old.private(root)
    sources = {
        k: src.ARCHIVES[k]
        for k in ("draw", "closure_localization", "gather_separation")
    }
    sources.update(
        {
            src.STUDY: direction.ARCHIVE,
            "conditional_amount_coverage": "2b6191c060e3258d5988b6a0b57d75f11a21390f8af852e73b469c0a86b571b6",
            pred.STUDY: archive,
        }
    )
    arc = [(root / k, old.bind(root / k, h)) for k, h in sources.items()]
    tag = old.read(root / prior.STUDY / "protocol.json")
    p = old.read(root / pred.STUDY / "protocol.json")
    if (
        tag["refs"] != old.digest(refs)
        or tag["paired"] != old.digest(paired / "paired.json")
        or p["code"] != old.digest(Path(pred.__file__))
        or p["spec"] != old.digest(pred.source.SPEC)
    ):
        raise ValueError("Provenance")
    out = root / STUDY
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": p["spec"],
        "archives": sources,
        "paired": tag["paired"],
        "refs": tag["refs"],
        "modules": [
            old.digest(Path(m.__file__))
            for m in (model, old, src, prior, src.base, previous)
        ],
        "helpers": model.signature(
            ("cluster_plan_rules", "summarize_visual_mates", "score_rule_recovery")
        ),
    }
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Protocol drift")
    cohort = old.cohort(paired, refs)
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
