"""Join locked proposal selections to previously reproduced S335 independent scores."""

import argparse
from pathlib import Path

from predict_stitch_program import digest, read

from experiments.structure import grade_graph_proposals as old
from experiments.structure import graph_confidence as pred

STUDY = "grade_graph_confidence"
SOURCE = "98fac4fdbe82a81b4e94cf353f76c217b03bbc7db4d1aa2d51156e74c7242f45"
store = old.store
FIELDS = old.FIELDS
CONTROLS = ("joint", "height", "vote", "shift")


def evaluate(items, sig):
    chosen, grade, *_ = items
    if any(
        grade["input"][k] != sig[k] or chosen["input"][k] != sig[k]
        for k in pred.vote.ARCHIVES
    ):
        raise ValueError("Wrong archive")
    out = {k: grade["results"][k] for k in ("joint", "height", "vote")}
    for k in pred.ARMS:
        name = chosen[k]["pick"]
        if name not in pred.vote.MODELS or chosen[k]["support"][name] != max(
            chosen[k]["support"].values()
        ):
            raise ValueError("Invalid pick")
        out[k] = grade["results"][name]
    return {
        **{k: grade[k] for k in (*old.GROUPS, "group") if k != "all"},
        "results": out,
    }


def tables(rows):
    t = {}
    pairs = []
    for g, n in old.GROUPS.items():
        sub = [r for r in rows if g == "all" or r[g]]
        if len(sub) != n:
            raise ValueError("Different group")
        for k in ("aligned", *CONTROLS):
            t[g, k] = {
                "group": g,
                "arm": k,
                "n": n,
                **{m: sum(r["results"][k][m] for r in sub) for m in FIELDS},
            }
        if g in ("all", "unseen", "novel"):
            for k in CONTROLS:
                diff = [
                    [r["results"]["aligned"][m] - r["results"][k][m] for m in FIELDS]
                    for r in sub
                ]
                pairs.extend(
                    {"group": g, "control": k, **v}
                    for v in old.intervals(sub, FIELDS, diff)
                )
    a, j = t["all", "aligned"], t["all", "joint"]
    gate = {
        "five": int(a["incidence"] >= 5 + j["incidence"]),
        "preserve": int(a["oriented"] >= j["oriented"] and a["named"] >= j["named"]),
        "novel": int(
            t["novel", "aligned"]["incidence"] >= t["novel", "joint"]["incidence"]
        ),
        "controls": int(
            a["incidence"] > max(t["all", k]["incidence"] for k in ("vote", "shift"))
        ),
    }
    return {
        "graph_confidence_scores.csv": list(t.values()),
        "graph_confidence_pairs.csv": pairs,
        "graph_confidence_gate.csv": [{**gate, "draw": int(all(gate.values()))}],
    }


def run(root, archive, full, published):
    p = read(root / pred.STUDY / "protocol.json")
    q = read(root / old.STUDY / "protocol.json")
    if (
        p["paired"] != q["paired"]
        or p["spec"] != digest(pred.SPEC)
        or p["code"] != digest(Path(pred.__file__))
        or q["code"] != digest(Path(old.__file__))
    ):
        raise ValueError("Different protocol")
    tag = {
        "code": digest(Path(__file__)),
        "spec": p["spec"],
        "paired": p["paired"],
        "refs": q["refs"],
        "archives": {pred.STUDY: archive, old.STUDY: SOURCE, **pred.vote.ARCHIVES},
        "modules": [digest(Path(m.__file__)) for m in (store, pred, old)],
    }
    if full:
        store.old.base.check(root / STUDY, "first")
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(items, sig),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("archive")
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
