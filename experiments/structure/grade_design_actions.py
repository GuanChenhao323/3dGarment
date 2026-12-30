"""Compare whole-garment decisions using unchanged S330 scoring and associations."""

import argparse
from pathlib import Path

from predict_stitch_program import digest, read

from experiments.structure import gather_hit_location as prior
from experiments.structure import grade_shared_intervals as old
from experiments.structure import predict_design_actions as pred

STUDY = "grade_design_actions"
store = old.store
ARMS = pred.ARMS
compare = old.compare


def evaluate(items, sig, ref):
    row, record, baseline, *inputs = items
    if row["input"] != {k: sig[k] for k in pred.ARCHIVES} or any(
        row[k] != baseline[k] for k in ("groups", "variable")
    ):
        raise ValueError("Prediction inputs changed")
    original = old.evaluate([baseline, *inputs], sig, ref)
    if any(record[k] != v for k, v in original.items()) or any(
        record["input"][k] != sig[k] for k in record["input"]
    ):
        raise ValueError("Original scores changed")
    if (
        set(row["codes"]) != set(ARMS)
        or row["codes"]["independent"] != baseline["codes"]["visual"]
        or row["codes"]["median"] != baseline["codes"]["median"]
    ):
        raise ValueError("Changed comparator")
    # The existing five-arm validator names its second slot prior.
    # It checks each supplied command against the same allowed changes.
    mapping = {k: ("forced" if k == "prior" else k) for k in old.ARMS}
    alt = {**baseline, "codes": {k: row["codes"][a] for k, a in mapping.items()}}
    out = old.evaluate([alt, *inputs], sig, ref)
    scores = {a: out["scores"][k] for k, a in mapping.items()}
    scores["independent"] = original["scores"]["visual"]
    for k, v in scores.items():
        a = row["choices"].get(k)
        v["kept"] = int(a == 0)
        if a is None:
            if row["variable"] and k not in ("median", "independent"):
                raise ValueError("Missing action")
            continue
        if not 0 <= a <= len(pred.fit.GRID) or (k == "forced" and not a):
            raise ValueError("Invalid action")
        for j in row["variable"]:
            b = row["codes"]["median"][j]
            want = [*b[:2], float(pred.fit.GRID[a - 1])] if a else b
            if row["codes"][k][j] != want:
                raise ValueError("Inconsistent joint decision")
    return {**out, "scores": scores}


def tables(rows):
    totals = {}
    pairs = []
    for g, n in (("all", 500), ("unseen", 111), ("novel", 42)):
        pop = [r for r in rows if g == "all" or r[g]]
        if len(pop) != n:
            raise ValueError("Changed group")
        for k in ARMS:
            z = {
                "group": g,
                "arm": k,
                "n": n,
                "requests": sum(r["requests"] for r in pop),
                "bundles": sum(r["bundles"] for r in pop),
                "affected": sum(bool(r["requests"]) for r in pop),
            }
            z.update(
                {f: sum(r["scores"][k][f] for r in pop) for f in pop[0]["scores"][k]}
            )
            z["recovered"] = sum(
                r["reason"] == "value" and r["scores"][k]["full"] for r in pop
            )
            z["lost"] = sum(
                r["reason"] == "correct" and not r["scores"][k]["full"] for r in pop
            )
            totals[g, k] = z
            if k != "visual":
                diff = [
                    [r["scores"]["visual"]["full"] - r["scores"][k]["full"]]
                    for r in pop
                ]
                (comp,) = compare.paired(pop, ["full"], diff)
                pairs.append({"group": g, "control": k, **comp})
    a = totals["all", "visual"]["full"]
    gate = {
        "plus_five": int(a - totals["all", "median"]["full"] >= 5),
        "controls": int(
            a > max(totals["all", k]["full"] for k in ("zero", "independent", "shift"))
        ),
    }
    (bound,) = [
        r["lo"] for r in pairs if (r["group"], r["control"]) == ("all", "median")
    ]
    return {
        "design_action_scores.csv": list(totals.values()),
        "design_action_pairs.csv": pairs,
        "design_action_gate.csv": [
            {**gate, "advance": int(all(gate.values())), "positive": int(bound > 0)}
        ],
    }


def run(root, paired, refs, archive, full, published):
    cfg = read(root / old.STUDY / "protocol.json")
    draw = read(root / pred.STUDY / "protocol.json")
    if (
        cfg["paired"] != digest(paired / "paired.json")
        or cfg["refs"] != digest(refs)
        or draw["paired"] != cfg["paired"]
        or cfg["code"] != digest(Path(old.__file__))
        or draw["code"] != digest(Path(pred.__file__))
        or draw["spec"] != digest(pred.fit.SPEC)
        or draw["archives"] != pred.ARCHIVES
    ):
        raise ValueError("Changed scoring or prediction")
    tag = {
        "code": digest(Path(__file__)),
        "spec": draw["spec"],
        "paired": cfg["paired"],
        "refs": cfg["refs"],
        "archives": {pred.STUDY: archive, **prior.ARCHIVES},
        "helpers": [
            digest(Path(q.__file__))
            for q in (old, prior, compare, pred, store, old.parent, old.audit)
        ],
    }
    if full:
        store.old.base.check(root / STUDY, "first")
    pop = store.old.cohort(paired, refs)
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(items, sig, pop[i - 1]),
        tables,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "paired", "refs"):
        parser.add_argument(key, type=Path)
    parser.add_argument("archive")
    for key in ("full", "published"):
        parser.add_argument("--" + key, action="store_true")
    run(**vars(parser.parse_args()))
