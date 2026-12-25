"""Choose one drawing plan from frozen count votes and grade only after sealing."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from select_graph_ridge import ORDER

from experiments.structure import grade_count_frontier as prior

old = prior.old
model = prior.model
src = prior.src
SPEC = Path("docs/count-vote.md")
PRED = "select_count_vote"
GRADE = "grade_count_vote"
BANKS = ("original", "degree", "distinct")
ARMS = ("first", *BANKS)
SOURCES = {
    src.STUDY: "770ea0d952e12e21d21d2273d492b63e2d75c3d5ce2e20871fc5b3227fd29b4e",
    **src.ARCHIVES,
    **{
        k: prior.prior.ARCHIVES[k] for k in ("plans", "typed_draw", "typed_repeat_draw")
    },
}
BASE = "eb7d06fcfb0aa295c37b2b3e5ddab01f9bcf621ff8e2d8b3c6683cc8ae4823cd"


def vote(options, counts):
    if len(counts) != 9 or not 1 <= len(options) <= 4:
        raise ValueError("Invalid list")
    freq = Counter(counts)
    weight = [freq[n] for n in options]
    return {"counts": options, "support": weight, "pick": weight.index(max(weight))}


def choose(items, sig):
    fresh, entry, plans, first, one, reps = items
    if (
        fresh["input"] != sig[1:3]
        or plans["plan"] != sig[1]
        or one["input"] != sig[3]
        or reps["input"] != sig[4]
    ):
        raise ValueError("Wrong prediction inputs")
    banks = {k: plans["outputs"][k]["items"] for k in BANKS[:-1]}
    banks["distinct"] = fresh["items"]
    runs = {ORDER[0][0]: one["plans"], **reps["plans"]}
    nine = [runs[s][k]["actions"] for s, k in ORDER]
    joint = first["plans"]["joint"]["actions"]
    if (
        any(b[0]["candidate"]["actions"] != joint for b in banks.values())
        or entry["candidates"][0]["actions"] != joint
        or one["plans"]["joint"]["actions"] != joint
    ):
        raise ValueError("Changed baseline")

    def count(t):
        return len(old.shape(t)[1])

    counts = [count(t) for t in nine]
    return {
        "voters": counts,
        "outputs": {
            k: vote([count(o["candidate"]["actions"]) for o in v], counts)
            for k, v in banks.items()
        },
    }


def summarize(graded, choice):
    if graded["counts"] != choice["counts"]:
        raise ValueError("Order changed")
    j = choice["pick"]
    items = graded["items"]
    selected = choice["counts"][j]
    hit = int(
        any(
            x["sewn"] and c == selected
            for x, c in zip(items, choice["counts"], strict=True)
        )
    )
    support = int(
        any(x["sewn"] and w for x, w in zip(items, choice["support"], strict=True))
    )
    return {
        **{k: items[j][k] for k in prior.METRICS},
        "changed": int(j != 0),
        "within": hit,
        "available": graded["scores"]["sewn"],
        "supported": support,
    }


def score(items, sig):
    pred, base = items
    if pred["input"][:3] != base["input"][:3]:
        raise ValueError("Unpaired grade")
    results = {}
    for k in BANKS:
        choice = pred["outputs"][k]
        g = base["outputs"][k]
        if choice != vote(g["counts"], pred["voters"]):
            raise ValueError("Selection drift")
        results[k] = summarize(g, choice)
    item = base["outputs"]["original"]["items"][0]
    results["first"] = {
        **{k: item[k] for k in prior.METRICS},
        "changed": 0,
        "within": item["sewn"],
        "available": item["sewn"],
        "supported": int(
            item["sewn"] and pred["outputs"]["original"]["support"][0] > 0
        ),
    }
    if results["distinct"]["within"] != results["distinct"]["sewn"]:
        raise ValueError("Repeated counts")
    return {"arms": results, **{g: base[g] for g, _ in prior.GROUPS if g != "all"}}


def decision(scores, extra):
    z = scores["all", "distinct"]
    controls = ARMS[:-1]
    rules = {
        "gain5": int(all(z["sewn"] >= scores["all", k]["sewn"] + 5 for k in controls)),
        "program": int(
            all(z["program"] >= scores["all", k]["program"] for k in controls)
        ),
        "unseen": int(
            all(
                scores["unseen", "distinct"]["sewn"] >= scores["unseen", k]["sewn"]
                for k in controls
            )
        ),
    }
    return {**rules, "advance": int(all(rules.values())), **extra}


def tables(rows):
    scores = {}
    effects = []
    for g, n in prior.GROUPS:
        seq = [r["arms"] for r in rows if g == "all" or r[g]]
        if len(seq) != n:
            raise ValueError("Population drift")
        for k in ARMS:
            vals = {m: sum(a[k][m] for a in seq) for m in seq[0][k]}
            scores[g, k] = {"group": g, "arm": k, "n": n, **vals}
        for k in ARMS[:-1]:
            diff = np.array(
                [[a["distinct"][m] - a[k][m] for m in prior.METRICS] for a in seq]
            )
            for m, d, (mean, lo, hi) in zip(
                prior.METRICS, diff.T, prior.interval(diff), strict=True
            ):
                effects.append(
                    {
                        "group": g,
                        "control": k,
                        "metric": m,
                        "gain": int((d > 0).sum()),
                        "loss": int((d < 0).sum()),
                        "delta_ppm": int(mean),
                        "lo": int(lo),
                        "hi": int(hi),
                    }
                )

    def exclusive(a, b):
        return [
            r["arms"][a]
            for r in rows
            if r["arms"][a]["available"] and not r["arms"][b]["available"]
        ]

    plus = exclusive("distinct", "original")
    minus = exclusive("original", "distinct")
    if (len(plus), len(minus)) != (20, 4) or scores["all", "first"]["sewn"] != 301:
        raise ValueError("Prior drift")
    extra = {
        f"{label}_{field}": sum(r[field] for r in sub)
        for label, sub in (("new", plus), ("lost", minus))
        for field in ("available", "supported", "sewn")
    }
    return {
        "count_vote_scores.csv": list(scores.values()),
        "count_vote_pairs.csv": effects,
        "count_vote_gate.csv": [decision(scores, extra)],
    }


def run(root, grade, published):
    old.private(root)
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "archives": SOURCES,
        "helpers": model.signature(
            (
                "select_graph_ridge",
                "score_anonymous_beam",
                "summarize_visual_mates",
                "anonymous_pattern",
            )
        ),
        "modules": [
            old.digest(Path(m.__file__)) for m in (old, model, src, prior, prior.prior)
        ],
    }
    out = root / PRED
    if grade:
        if old.read(out / "protocol.json") != stamp:
            raise ValueError("Wrong prediction protocol")
        stamp = {
            **stamp,
            "archives": {PRED: old.digest(out / "all/done.json"), prior.STUDY: BASE},
        }
        out = root / GRADE
    arc = [(root / k, old.bind(root / k, h)) for k, h in stamp["archives"].items()]
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Stale protocol")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            sig = [idx[f"case_{i:03d}.json"] for _, idx in arc]
            items = [old.checked(p, idx, i) for p, idx in arc]
            result = score(items, sig) if grade else choose(items, sig)
            rows.append({"rank": i, "input": sig, **result})
        model.save(
            out, part, rows, published, tables(rows) if grade and n == 500 else None
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--grade", action="store_true")
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
