"""Evaluate frozen contact-count choices against independent per-proposal grades."""

import argparse
from pathlib import Path

import numpy as np

from experiments.structure import select_contact_counts as pred

vote = pred.vote
prior = vote.prior
old = pred.old
model = pred.model
STUDY = "grade_contact_counts"
ARCHIVES = {
    pred.STUDY: "249c58b03104fff21d3e1403bff55f809ad82ffeb80a1a4e1e2b05bc7c1e9362",
    prior.STUDY: vote.BASE,
    vote.PRED: "6de7662280b7d465ad324955ca53c3fd63e8ad7cea03fd22d047f6fdf3dd8cba",
    vote.GRADE: "b595335905c49b1344ecdb77b8ea132199595e380c44368036cf090403c86e03",
}
POLICIES = ("first", "vote", *pred.POLICIES)
PRIMARY = ("distinct", "parts")
CONTROLS = (
    ("distinct", "direct"),
    ("distinct", "vote"),
    ("distinct", "rotated"),
    ("distinct", "prior"),
    ("original", "parts"),
    ("degree", "parts"),
)


def evaluate(items, sig):
    p, g, v, z = items
    if p["input"] != [g["input"][0], g["input"][2]] or z["input"] != [sig[2], sig[1]]:
        raise ValueError("Plan drift")
    prev = vote.score([v, g], [sig[2], sig[1]])
    if any(prev[k] != z[k] for k in prev):
        raise ValueError("Vote drift")
    results = {}
    for bank in vote.BANKS:
        options = p["outputs"][bank]
        actual = g["outputs"][bank]
        counts = actual["counts"]
        if counts != [t for t, _, _ in options["counts"]] or len(
            options["scores"]
        ) != len(counts):
            raise ValueError("Incompatible options")
        if any(t != c + e for t, c, e in options["counts"]):
            raise ValueError("Inconsistent decomposition")
        pick = {"first": 0, "vote": v["outputs"][bank]["pick"], **options["pick"]}
        if set(pick) != set(POLICIES):
            raise ValueError("Missing policy")
        results[bank] = {}
        for k, j in pick.items():
            if k in pred.POLICIES and j != max(
                range(len(counts)), key=lambda i: options["scores"][i][k]
            ):
                raise ValueError("Changed choice")
            scores = {m: actual["items"][j][m] for m in prior.METRICS}
            if k in ("first", "vote"):
                baseline = z["arms"]["first" if k == "first" else bank]
                if any(baseline[m] != x for m, x in scores.items()):
                    raise ValueError("Grade drift")
            results[bank][k] = {**scores, "changed": int(j != 0)}
    a = z["arms"]
    new = a["distinct"]["available"] and not a["original"]["available"]
    return {
        **{k: g[k] for k, _ in prior.GROUPS if k != "all"},
        "new": int(new),
        "unsupported": int(new and not a["distinct"]["supported"]),
        "outputs": results,
    }


def decision(index):
    def metric(key, field, g="all"):
        return index[(g, *key)][field]

    others = (*CONTROLS, ("distinct", "first"))
    tests = {
        "gain5": int(
            all(metric(PRIMARY, "sewn") >= metric(k, "sewn") + 5 for k in CONTROLS)
        ),
        "program": int(
            all(metric(PRIMARY, "program") >= metric(k, "program") for k in others)
        ),
        "unseen": int(
            all(
                metric(PRIMARY, "sewn", "unseen") >= metric(k, "sewn", "unseen")
                for k in others
            )
        ),
        "unsupported": int(metric(PRIMARY, "sewn", "unsupported") >= 1),
    }
    return {**tests, "advance": int(all(tests.values()))}


def tables(rows):
    scores = {}
    pairs = []
    for group, n in (*prior.GROUPS, ("new", 20), ("unsupported", 11)):
        sub = [r["outputs"] for r in rows if group == "all" or r[group]]
        if len(sub) != n:
            raise ValueError("Population")
        for bank in vote.BANKS:
            for k in POLICIES:
                scores[group, bank, k] = {
                    "group": group,
                    "bank": bank,
                    "policy": k,
                    "n": n,
                    **{
                        m: sum(r[bank][k][m] for r in sub)
                        for m in (*prior.METRICS, "changed")
                    },
                }
        if group in ("new", "unsupported"):
            continue
        comparisons = [(PRIMARY, ("distinct", k)) for k in POLICIES if k != "parts"]
        comparisons.extend((PRIMARY, (k, "parts")) for k in ("original", "degree"))
        comparisons.extend(
            (("distinct", k), ("distinct", "first"))
            for k in POLICIES
            if k not in ("parts", "first")
        )
        fields = ("sewn", "program")
        for (a, b), (c, d) in comparisons:
            diff = np.array([[r[a][b][m] - r[c][d][m] for m in fields] for r in sub])
            for m, v, (mean, lo, hi) in zip(
                fields, diff.T, prior.interval(diff), strict=True
            ):
                pairs.append(
                    {
                        "group": group,
                        "bank": a,
                        "policy": b,
                        "other": c,
                        "control": d,
                        "metric": m,
                        "gain": int((v > 0).sum()),
                        "loss": int((v < 0).sum()),
                        "delta_ppm": int(mean),
                        "lo": int(lo),
                        "hi": int(hi),
                    }
                )
    if [scores["all", "distinct", k]["sewn"] for k in ("first", "vote")] != [
        301,
        311,
    ] or scores["new", "distinct", "vote"]["sewn"] != 2:
        raise ValueError("S230 drift")
    return {
        "contact_count_scores.csv": list(scores.values()),
        "contact_count_pairs.csv": pairs,
        "contact_count_gate.csv": [decision(scores)],
    }


def run(root, published):
    old.private(root)
    arc = [(root / k, old.bind(root / k, h)) for k, h in ARCHIVES.items()]
    source = old.read(root / pred.STUDY / "protocol.json")
    if source["code"] != old.digest(Path(pred.__file__)) or source[
        "spec"
    ] != old.digest(pred.fit.SPEC):
        raise ValueError("Stale predictions")
    stamp = {
        "code": old.digest(Path(__file__)),
        "archives": ARCHIVES,
        "spec": source["spec"],
        "modules": [
            old.digest(Path(m.__file__)) for m in (pred, prior, old, model, vote)
        ],
        "helpers": model.signature(("summarize_visual_mates",)),
    }
    out = root / STUDY
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Updated protocol")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            sig = [idx[f"case_{i:03d}.json"] for _, idx in arc]
            items = [old.checked(p, idx, i) for p, idx in arc]
            rows.append({"rank": i, "input": sig, **evaluate(items, sig)})
        model.save(out, part, rows, published, tables(rows) if n == 500 else None)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
