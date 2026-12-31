"""Compute one-image and mixed-image position ceilings for sealed Joint programs."""

import argparse
import json
from collections import Counter
from pathlib import Path

from audit_realized_graphs import named
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import grade_rank_position as prev
from experiments.structure import rank_donors as donors

STUDY = "rank_donors"
SPEC = Path("docs/rank-donors.md")
HISTORY = "cc7e6e15962c99da2bc97ebf007ca2ab898053ad91988895d8d359b6fa325c55"
rt = prev.rt
store = prev.pred.store
METRICS = ("complete", "flip", "roles", "named", "mode_named")


def evaluate(items, sig, ref):
    hist, new, original, old, _ = items
    if any(hist["input"][k] != v for k, v in sig.items() if k != prev.STUDY):
        raise ValueError("History mismatch")
    bound = old["results"]["joint"]["limits"]
    baseline = hist["scores"]["source"]
    key = prev.base.prev.old.old.structure(json.loads(ref["geometry_text"]))
    forced, links = rt.ranks(key)
    source = rt.ranks(named(original["plans"]["joint"]))
    active = rt.active(source[0])
    rank = (
        active == rt.active(forced)
        and rt.pairs(source[1]).keys() == rt.pairs(links).keys()
    )
    if rank != bound["rank"]:
        raise ValueError("Rank limit drift")
    flags = {}
    witness = None
    for cutoff in (1, 4, 8, 16):
        if rank:
            ok, w = donors.recover(
                {p: source[0][p][1] for p in active},
                {p: forced[p][1] for p in active},
                new["support"],
                cutoff,
            )
            witness = w
        else:
            ok = False
        flags["all" + str(cutoff)] = ok
    n = -1 if witness is None else len(witness)
    flags.update(
        {"source": n == 0, "one": 0 <= n <= 1, "two": 0 <= n <= 2, "any": n >= 0}
    )
    result = {
        k: {
            m: int(ok) * (1 if m == "complete" else bound["rank_" + m]) for m in METRICS
        }
        for k, ok in flags.items()
    }
    if any(result["source"][m] != baseline[m] for m in METRICS) or any(
        result["any"][m]
        != hist["support"]["near" + ("_" + m if m != "complete" else "")]
        for m in METRICS
        if m != "flip"
    ):
        raise ValueError("S411 ceiling drift")
    return {
        **{k: hist[k] for k in ("group", "unseen", "novel")},
        "limits": result,
        "minimum": n,
        "witness": witness,
    }


def tables(rows):
    totals = {}
    hist = []
    for g, n in prev.base.prev.old.SUPPORT.items():
        sub = [r for r in rows if g == "all" or r[g]]
        if len(sub) != n:
            raise ValueError("Denominator")
        for k in ("source", "all1", "all4", "all8", "all16", "one", "two", "any"):
            totals[g, k] = {
                "group": g,
                "policy": k,
                "n": n,
                **{m: sum(v["limits"][k][m] for v in sub) for m in METRICS},
            }
        for m in METRICS:
            h = Counter(r["minimum"] for r in sub if r["limits"]["any"][m])
            hist.extend(
                {"group": g, "metric": m, "images": j, "count": v}
                for j, v in sorted(h.items())
            )
    gate = {
        k: int(
            all(
                totals[g, k]["named"] >= totals[g, "source"]["named"] + d
                for g, d in (("all", 15), ("unseen", 1))
            )
        )
        for k in ("all16", "one")
    }
    return {
        "rank_donors.csv": list(totals.values()),
        "rank_donor_histogram.csv": hist,
        "rank_donor_gate.csv": [gate],
    }


def run(root, paired, refs, full, published):
    cfg = read(root / prev.STUDY / "protocol.json")
    if (
        digest(Path(prev.__file__)) != cfg["code"]
        or cfg["paired"] != digest(paired / "paired.json")
        or cfg["refs"] != digest(refs)
    ):
        raise ValueError("Protocol mismatch")
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "paired": cfg["paired"],
        "refs": cfg["refs"],
        "modules": [digest(Path(m.__file__)) for m in (donors, prev, rt, store)],
        "helpers": signature(
            ("stitch_topology", "audit_realized_graphs", "score_anonymous_beam")
        ),
        "archives": {
            prev.STUDY: HISTORY,
            prev.pred.STUDY: cfg["archives"][prev.pred.STUDY],
            prev.pred.PLAN: cfg["archives"][prev.pred.PLAN],
            prev.base.STUDY: prev.HISTORY,
            prev.base.prev.STUDY: prev.base.HIST,
        },
    }
    if full:
        store.old.base.check(root / STUDY, "first")
    cohort = prev.base.prev.old.old.cohort(paired, refs)
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(items, sig, cohort[i - 1]),
        tables,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "paired", "refs"):
        cli.add_argument(key, type=Path)
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
