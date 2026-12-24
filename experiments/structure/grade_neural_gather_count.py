"""Test neural count and site predictions on the original signed addresses."""

import argparse
from pathlib import Path

from experiments.structure import gather_separation as sep
from experiments.structure import pair_magnitude as mag
from experiments.structure import predict_neural_gather_count as pred

old = pred.old
model = pred.model
STUDY = "grade_neural_gather_count"
ARMS = (*pred.ARMS, "supplied")


def evaluate(rows, sig, ref):
    raw, loc, g, est = rows
    if est["input"][1] != sig[0] or g["input"][0] != sig[1] or g["input"][2] != sig[0]:
        raise ValueError("Inconsistent sources")
    item = raw["drawings"][raw["owners"]["joint"]]["entries"]["separate"]
    if pred.freeze(est["p"], est["median"], item["rules"]) != {
        k: est[k] for k in ("p", "median", "law", "ranking", "values", "decisions")
    }:
        raise ValueError("Changed predictions")
    truth = sep.base.expected(*sep.base.reference(ref))
    count = sum(k == "gather" for k, *_ in truth.values())
    ordered = g["order"]
    m = {tuple(a): tuple(b) for a, b in loc["addresses"]} if ordered else {}
    if bool(m) != bool(ordered):
        raise ValueError("Mapping drift")
    out = {
        "separated": int(g["group"] == "separated"),
        "order": ordered,
        "unseen": loc["unseen"],
        "novel": loc["novel"],
        "scores": {},
    }
    # A target count has no interpretation on an incompatible order.
    supplied = (
        pred.choose(est["values"], set(est["ranking"][:count])) if ordered else []
    )
    for arm, v in {**est["decisions"], "supplied": supplied}.items():
        n = sum(bool(t) for t in v)
        grade = (
            sep.recovery(item["drawing"]["geometry"], v, m, truth)
            if ordered
            else dict.fromkeys(("sites", "sides", "amounts"), 0)
        )
        grade.update(
            count=int(ordered and n == count),
            few=int(ordered and n < count),
            many=int(ordered and n > count),
        )
        if (
            not 0
            <= grade["amounts"]
            <= grade["sides"]
            <= grade["sites"]
            <= grade["count"]
            <= ordered
        ):
            raise ValueError("Nested events")
        if arm == "original" and any(
            grade[k] != g[k] for k in ("sites", "sides", "amounts")
        ):
            raise ValueError("S209 drift")
        out["scores"][arm] = grade
    return out


def gate(z):
    a = z["all", "mode"]
    b = z["all", "original"]
    m = z["separated", "mode"]
    c = z["separated", "original"]
    s = z["separated", "supplied"]
    draw = int(
        m["sides"] >= c["sides"] + 5
        and a["sides"] >= b["sides"]
        and a["amounts"] >= b["amounts"]
        and m["amounts"] >= c["amounts"]
    )
    recover = int(s["new_directed"] * 2 >= 67)
    advantage = int(
        s["sides"] >= max(z["separated", k]["sides"] for k in pred.ARMS) + 5
    )
    return {
        "draw": draw,
        "half": recover,
        "advantage": advantage,
        "learn": int(not draw and recover and advantage),
    }


def tables(rows):
    lookup = {}
    for group, n in (("all", 500), ("separated", 296), ("unseen", 111), ("novel", 42)):
        seq = [r for r in rows if group == "all" or r[group]]
        if len(seq) != n:
            raise ValueError("Cohort")
        for k in ARMS:
            stats = [(r["scores"][k], r["scores"]["original"]) for r in seq]
            z = {
                "group": group,
                "arm": k,
                "n": n,
                "order": sum(r["order"] for r in seq),
            }
            for f in ("count", "few", "many", "sites", "sides", "amounts"):
                z[f] = sum(a[f] for a, _ in stats)
                if f in ("sites", "sides", "amounts"):
                    z[f + "_gain"] = sum(a[f] > b[f] for a, b in stats)
                    z[f + "_loss"] = sum(a[f] < b[f] for a, b in stats)
            z["new_directed"] = sum(a["sides"] and not b["sites"] for a, b in stats)
            lookup[group, k] = z
    s = lookup["separated", "original"]
    if (s["order"], s["sites"], s["sides"], s["amounts"]) != (143, 76, 70, 2):
        raise ValueError("Baseline")
    return {
        "neural_gather_counts.csv": list(lookup.values()),
        "neural_gather_gate.csv": [gate(lookup)],
    }


def run(root, paired, refs, archive, published):
    old.private(root)
    arcs = {
        "draw": pred.src.ARCHIVES["draw"],
        mag.prior.STUDY: mag.ARCHIVES[mag.prior.STUDY],
        sep.STUDY: mag.ARCHIVES[sep.STUDY],
        pred.STUDY: archive,
    }
    arc = [(root / k, old.bind(root / k, h)) for k, h in arcs.items()]
    tag = old.read(root / mag.prior.STUDY / "protocol.json")
    p = old.read(root / pred.STUDY / "protocol.json")
    if (
        tag["paired"] != old.digest(paired / "paired.json")
        or tag["refs"] != old.digest(refs)
        or p["paired"] != tag["paired"]
        or p["spec"] != old.digest(pred.SPEC)
        or p["code"] != old.digest(Path(pred.__file__))
    ):
        raise ValueError("Protocol drift")
    out = root / STUDY
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": p["spec"],
        "archives": arcs,
        "refs": tag["refs"],
        "paired": tag["paired"],
        "modules": [
            old.digest(Path(m.__file__)) for m in (old, model, sep, sep.base, pred)
        ],
        "helpers": model.signature(("score_rule_recovery", "score_stitch_program")),
    }
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Grade drift")
    cohort = old.cohort(paired, refs)
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            sig = [idx[f"case_{i:03d}.json"] for _, idx in arc]
            items = [old.checked(p, idx, i) for p, idx in arc]
            rows.append(
                {"rank": i, "input": sig, **evaluate(items, sig, cohort[i - 1])}
            )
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
