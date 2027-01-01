"""Privileged test of the count decoder with reference totals and no geometry features."""

import argparse
import json
from pathlib import Path

import torch
from predict_stitch_program import digest, read

from experiments.structure import grade_count_prefix as grade

pred = grade.pred
store = grade.store
STUDY = "reference_count_prefix"
SPEC = Path("docs/reference-count-prefix.md")
FIT = "37e34e298d8c4f1482c3ad4fb342b743540b041ebceeb64abebc3264bfc0cf38"
SOURCES = {
    pred.STUDY: "4e0c826be9c6083a178620559ec2b31ff8bc6bfa941fffaf23cecc7fe8ad852d",
    grade.STUDY: "1eab2de7145203d6d8507a4932a14243afaf83c25983b10076ebdbccb77f26bf",
}
ARMS = ("empty", "expanded", "ref3", "ref5")
METRICS = (
    "valid",
    "panels",
    "stitches",
    "both",
    "real3",
    "incidence",
    "oriented",
    "exact",
    "real5",
    "kind",
    "directed",
    "full",
)
PAIRS = (("ref3", "empty"), ("ref5", "ref3"), ("ref5", "expanded"))


def intervene(row, true_code, maxima, generate):
    cache = {tuple(e["code"]): e["plan"] for e in row["entries"]}
    proposals = {}
    origin = {}
    requests = {}
    for n in (3, 5):
        arm = "ref" + str(n)
        key = tuple(true_code[:n])
        if key in cache:
            origin[arm] = "reused"
            proposals[arm] = cache[key]
        elif any(a > b for a, b in zip(key, maxima[:n], strict=True)):
            origin[arm] = "range"
            proposals[arm] = {"failure": "range"}
        else:
            origin[arm] = "decoded"
            requests[arm] = [key]
    if requests:
        new = generate(requests)
        for k, (idx,) in new["address"].items():
            entry = new["entries"][idx]
            if tuple(entry["code"]) != requests[k][0]:
                raise ValueError("Prefix drift")
            proposals[k] = entry["plan"]
    return proposals, origin


def decision(table):
    values = table["unseen", "all"]
    directed = values["ref5"]["directed"] - values["ref3"]["directed"]
    order = values["ref5"]["oriented"] - values["ref3"]["oriented"]
    delta = values["ref3"]["oriented"] - values["empty"]["oriented"]
    return {
        "directed": directed,
        "order": order,
        "structural": delta,
        "predict_ops": int(directed >= 5 and order >= 0),
        "predict_structure": int(delta >= 10),
    }


def tables(rows):
    totals = {}
    pairs = []
    for group, n in grade.SIZES.items():
        seq = [r for r in rows if group == "all" or r[group]]
        if len(seq) != n:
            raise ValueError("Population drift")
        for subset in ("all", "seen5", "missing5"):
            data = [
                r
                for r in seq
                if subset == "all" or r["trained5"] == int(subset == "seen5")
            ]
            totals[group, subset] = {
                k: {
                    "group": group,
                    "subset": subset,
                    "arm": k,
                    "n": len(data),
                    "trained3": sum(r["trained3"] for r in data),
                    **{
                        m: sum(r["origin"].get(k) == m for r in data)
                        for m in ("range", "decoded", "reused")
                    },
                    **{m: sum(r["scores"][k][m] for r in data) for m in METRICS},
                }
                for k in ARMS
            }
        cols = [
            (a, b, m)
            for a, b in PAIRS
            for m in ("real3", "oriented", "real5", "kind", "directed", "full")
        ]
        delta = [
            [r["scores"][a][m] - r["scores"][b][m] for a, b, m in cols] for r in seq
        ]
        stats = grade.cluster([r["group"] for r in seq], delta)
        for (a, b, m), d, t in zip(cols, zip(*delta, strict=True), stats, strict=True):
            pairs.append(
                {
                    "group": group,
                    "arm": a,
                    "control": b,
                    "metric": m,
                    "gain": d.count(1),
                    "loss": d.count(-1),
                    **{k: t[k] for k in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")},
                }
            )
    return {
        "reference_prefix_scores.csv": [v for g in totals.values() for v in g.values()],
        "reference_prefix_pairs.csv": pairs,
        "reference_prefix_gate.csv": [decision(totals)],
    }


@torch.no_grad()
def run(
    features, data, serial, plain, root, tower, cells, paired, refs, full, published
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    identity, model, m, search, x = pred.load(
        root, features, data, serial, plain, tower, cells, FIT
    )
    meta = read(root / grade.STUDY / "protocol.json")
    if not (
        identity == digest(paired / "paired.json") == meta["paired"]
        and meta["refs"] == digest(refs)
        and meta["code"] == digest(Path(grade.__file__))
        and read(root / pred.STUDY / "protocol.json")["code"]
        == digest(Path(pred.__file__))
        and meta["archives"][pred.STUDY] == SOURCES[pred.STUDY]
    ):
        raise ValueError("Wrong source")
    h = model.image(x)
    maxima = model.counts.amax(0).tolist()
    pop = grade.cohort(paired, refs)
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "archives": SOURCES,
        "fit": FIT,
        "paired": identity,
        "refs": digest(refs),
    }

    def process(i, items, sig):
        row, past = items
        if past["input"][pred.STUDY] != sig[pred.STUDY]:
            raise ValueError("Different drawings")
        ref = pop[i - 1]
        target = grade.structure(json.loads(ref["geometry_text"]))
        labels = grade.expected(*grade.reference(ref))
        truth = grade.rings(grade.annotated(target, truth=labels), True)
        code = grade.counts(target, labels.values())

        def generate(requests):
            return pred.predict(model, x[i - 1 : i], h[i - 1 : i], search, m, requests)

        plans, origin = intervene(row, code, maxima, generate)
        scores = {
            k: grade.score({"plan": plans[k], "code": code[:n]}, target, truth, code)
            for n, k in [(3, "ref3"), (5, "ref5")]
        }
        for k in ("empty", "expanded"):
            e = row["entries"][row["address"][k][0]]
            scores[k] = grade.score(e, target, truth, code)
            if scores[k] != past["outputs"][k][0]:
                raise ValueError("Changed blind arm")
        return {
            **{
                k: past[k] for k in ("group", "unseen", "novel", "trained3", "trained5")
            },
            "plans": plans,
            "origin": origin,
            "scores": scores,
        }

    if full:
        store.old.base.check(root / STUDY, "first")
    store.stage(root, STUDY, tag, full, published, process, tables)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "root",
        "tower",
        "cells",
        "paired",
        "refs",
    ):
        p.add_argument(k, type=Path)
    for k in ("--full", "--published"):
        p.add_argument(k, action="store_true")
    run(**vars(p.parse_args()))
