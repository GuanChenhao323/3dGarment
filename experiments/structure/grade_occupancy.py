"""Use true add/drop counts only after both generators' edit lists have been sealed."""

import argparse
import json
from fractions import Fraction
from pathlib import Path

from paired8_transfer import load_sources
from predict_stitch_program import digest, read
from seam_fragments import signature
from select_by_draft import draft
from stitch_topology import structure

from experiments.structure import audit_occupancy as prior
from experiments.structure import predict_occupancy as pred

store = pred.store
check = pred.check
STUDY = "grade_occupancy"
SOURCE = "d8f1dc1a48aadd4b0e29d6e6e56b33692fe838270479e16763a5ac7f18be9aac"
POLICIES = ("size", "shift", "local")


def assess(source, target, w, lst):
    check((source is None) == (lst is None))
    if isinstance(w, str) or w["cost"] not in (2, 4):
        return None
    check(w == json.loads(json.dumps(pred.cost.witness(source, target, False))))
    s = source[0]
    u = pred.cost.masks(source)
    required = sorted(map(len, pred.cost.masks(target).values()))
    a, b = w["add"], w["drop"]
    good, total, panels = pred.model.chance(
        list(s.values()), [len(u[k]) for k in s], required, a, b
    )
    hits = {}
    for k in POLICIES:
        trial = {x: set(pos) for x, pos in u.items()}
        for tag, n in (("add", a), ("drop", b)):
            change = lst[k][tag][:n]
            check(len(change) == n)
            for x, i in change:
                check(0 <= i < s[x] and (i in trial[x]) == (tag == "drop"))
                if tag == "add":
                    trial[x].add(i)
                else:
                    trial[x].remove(i)
        hits[k] = int(sorted(map(len, trial.values())) == required)
    return {
        "add": a,
        "drop": b,
        "cost": a + b,
        "panels": panels,
        "good": good,
        "total": total,
        "hits": hits,
    }


def measure(i, items, src):
    proposals, old = items
    get, _raw, cases, texts, refs = src
    _, _, q = get(i)
    check(q == old["source8"] and cases[i - 1]["design_id"] == refs[i - 1]["design_id"])
    target = structure(json.loads(refs[i - 1]["geometry_text"]))
    grades = {}
    for k in pred.ARMS:
        s = draft(texts[k][i - 1], k)
        grades[k] = assess(
            s, target, old["out"][k]["witness"]["oriented"], proposals["lists"][k]
        )
    return {**{k: old[k] for k in prior.GROUPS if k != "all"}, "grades": grades}


def tables(rows):
    stats = []
    pairs = []
    decisions = []
    for g, n in prior.GROUPS.items():
        sub = [r for r in rows if g == "all" or r[g]]
        check(len(sub) == n)
        for k in pred.ARMS:
            pool = [r["grades"][k] for r in sub if r["grades"][k] is not None]
            for a, b in [(-1, -1), *((j, m - j) for m in (2, 4) for j in range(m + 1))]:
                part = [r for r in pool if a < 0 or (r["add"], r["drop"]) == (a, b)]
                expectation = sum(
                    (Fraction(r["good"], r["total"]) for r in part), Fraction()
                )
                hits = {h: sum(x["hits"][h] for x in part) for h in POLICIES}
                stats.append(
                    {
                        "group": g,
                        "arm": k,
                        "n": n,
                        "add": a,
                        "drop": b,
                        "eligible": len(part),
                        **hits,
                        "expected_micro": round(1e6 * expectation),
                        "optimal_masks": sum(r["good"] for r in part),
                        "unique": sum(r["good"] == 1 for r in part),
                        **{
                            "panels_" + str(j): sum(r["panels"] == j for r in part)
                            for j in range(1, 5)
                        },
                    }
                )
                if a < 0:
                    for h in ("size", "shift"):
                        delta = [r["hits"]["local"] - r["hits"][h] for r in part]
                        pairs.append(
                            {
                                "group": g,
                                "arm": k,
                                "control": h,
                                "n": n,
                                "eligible": len(part),
                                "gain": delta.count(1),
                                "loss": delta.count(-1),
                                "tie": delta.count(0),
                            }
                        )
                    decisions.append(
                        {
                            "group": g,
                            "arm": k,
                            "beats": int(
                                hits["local"]
                                > max(hits["size"], hits["shift"], expectation)
                            ),
                            "three": int(hits["local"] >= 3),
                        }
                    )
    passed = {
        k: int(
            all(
                r["beats"] and (r["group"] != "novel" or r["three"])
                for r in decisions
                if r["group"] in ("novel", "all") and r["arm"] == k
            )
        )
        for k in pred.ARMS
    }
    return {
        "occupancy_rank.csv": stats,
        "occupancy_pairs.csv": pairs,
        "occupancy_gate.csv": [passed],
    }


def run(root, val, adr, refs, archive, full, published):
    store.old.private(root)
    store.old.bind(root / pred.STUDY, archive)
    cfg = read(root / pred.STUDY / "protocol.json")
    before = read(root / prior.STUDY / "protocol.json")
    hashes, *src = load_sources(val, adr, refs)
    check(
        cfg["code"] == digest(Path(pred.__file__))
        and cfg["spec"] == digest(pred.SPEC)
        and cfg["fit"] == digest(root / pred.FIT / "all/done.json")
        and before["refs"] == digest(refs)
        and hashes == before["drawings"]
        and before["code"] == digest(Path(prior.__file__))
        and cfg["validation"] == before["validation"]
    )
    tag = {
        "code": digest(Path(__file__)),
        "spec": cfg["spec"],
        "refs": before["refs"],
        "validation": cfg["validation"],
        "archives": {pred.STUDY: archive, prior.STUDY: SOURCE},
        "modules": [
            digest(Path(k.__file__))
            for k in (pred, pred.model, pred.cost, store, prior)
        ],
        "helpers": signature(
            (
                "paired8_transfer",
                "stitch_topology",
                "select_by_draft",
                "score_stitch_program",
                "paired_endpoint",
            )
        ),
    }
    if full:
        store.old.base.check(root / STUDY, "first")
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: measure(i, items, src),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "val", "adr", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("archive")
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
