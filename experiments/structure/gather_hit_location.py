"""Account for individual improvements and label-assisted whole-design ceilings."""

import argparse
from pathlib import Path

from compare_visible_repairs import pair
from predict_stitch_program import digest, read
from score_rule_recovery import agreement

from experiments.structure import grade_shared_intervals as parent
from sewable.gen.stitch_program import expand

store = parent.store
audit = parent.audit
pred = parent.pred
STUDY = "gather_hit_location"
SPEC = Path("docs/gather-hit-location.md")
ARCHIVES = {
    parent.STUDY: "8b8c54f3653728b9b01c1aaa17db120a1cd08076284b2847eb777f925bbad8ab",
    pred.STUDY: "2792de1690237e932a24cbaae290f3c56e2cb84712ca4c6defeda2356969cbcd",
    **parent.parent.ARCHIVES,
}
STRATA = ("incomplete", "roles", "ease", "gather", "correct")
METHODS = ("whole", "group", "grid", "shared", "continuous")


def ceilings(hits, groups, refs, valid):
    full = {k: int(valid and all(v)) for k, v in hits.items()}
    if not valid or not all(ok for t, ok in enumerate(hits["median"]) if t not in refs):
        return dict.fromkeys(METHODS, 0)
    limits = [
        pred.source.vote.bounds([refs[t][0] for t in ts], [refs[t][1] for t in ts])
        for ts in groups.values()
    ]
    return {
        "whole": max(full.values()),
        "group": int(
            all(
                any(all(v[t] for t in ts) for v in hits.values())
                for ts in groups.values()
            )
        ),
        "grid": int(
            all(any(lo <= v <= hi for v in pred.fit.GRID) for lo, hi in limits)
        ),
        "shared": int(
            max([1.1, *[lo for lo, _ in limits]])
            <= min([3.0, *[hi for _, hi in limits]])
        ),
        "continuous": int(all(lo <= hi for lo, hi in limits)),
    }


def evaluate(items, sig, ref, m):
    old, new, grade, row, history, _top, *inputs = items
    check = parent.evaluate(items[1:], sig, ref)
    if any(old[k] != v for k, v in check.items()) or any(
        old["input"][k] != sig[k] for k in old["input"]
    ):
        raise ValueError("Changed score")
    plan, obj, _, baseline = parent.parent.old.draw.inputs(inputs, sig)
    trace = (
        history["proof"][inputs[0]["owners"]["coupled_image"]]
        if row["same"]
        else grade["proof"]["a"]
    )["initial"]["correspondence"]
    truth = audit.expected(*audit.reference(ref))
    slots = pred.axis.addresses({**plan, "operations": baseline}, m)
    groups = {}
    for t in new["variable"]:
        h, j, s = slots[t]
        c = m["bank"][h][j][0][s]
        role = pred.source.vote.donor(c, m["flat_vocab"][h][s][2])
        groups.setdefault(f"{h}_{j}_{role}", []).append(t)
    if sorted(groups) != new["groups"]:
        raise ValueError("Changed groups")
    scores = old["scores"]
    base = scores["median"]
    hits = {}
    amounts = {}
    gathers = set()
    for arm, ops in new["codes"].items():
        mask = []
        for t, (link, op, stitch) in enumerate(
            zip(trace, expand(obj, ops), obj["stitches"], strict=True)
        ):
            if link["source"] != "gt_match":
                mask.append(0)
                continue
            kind, donor, value, length = truth[pair(*link["gt"])]
            direction = tuple(stitch[0] if tuple(link["gt"][0]) == donor else stitch[1])
            mask.append(agreement(kind, value, length, op, direction).get("three", 0))
            if kind == "gather":
                gathers.add(t)
                if t in new["variable"]:
                    amounts[t] = (value, length)
        z = scores[arm]
        if (
            sum(mask),
            sum(mask[t] for t in gathers),
            int(z["complete"] and all(mask)),
        ) != (z["hits"], z["gather_hits"], z["full"]):
            raise ValueError("Seam reproduction failed")
        hits[arm] = mask
    if base["valid_side"] and sorted(amounts) != new["variable"]:
        raise ValueError("Invalid variable address")
    reason = old["reason"]
    if reason == "value":
        reason = "gather" if base["gather_hits"] < base["gather_target"] else "ease"
    elif reason not in STRATA:
        reason = "roles"
    delta = [v - b for b, v in zip(hits["median"], hits["visual"], strict=True)]
    return {
        "stage": reason,
        "gain": delta.count(1),
        "loss": delta.count(-1),
        "base": base["full"],
        "visual": scores["visual"]["full"],
        "bounds": ceilings(hits, groups, amounts, base["valid_side"]),
    }


def tables(rows):
    stages = []
    for s in STRATA:
        pop = [r for r in rows if r["stage"] == s]
        stages.append(
            {
                "stage": s,
                "n": len(pop),
                **{
                    k: sum(r[k] for r in pop)
                    for k in ("gain", "loss", "base", "visual")
                },
                "better": sum(r["gain"] > 0 for r in pop),
                "worse": sum(r["loss"] > 0 for r in pop),
                "mixed": sum(min(r["gain"], r["loss"]) > 0 for r in pop),
            }
        )
    caps = []
    for k in METHODS:
        caps.append(
            {
                "method": k,
                "n": len(rows),
                "possible": sum(r["bounds"][k] for r in rows),
                "new": sum(r["bounds"][k] and not r["base"] for r in rows),
                "lost": sum(r["base"] and not r["bounds"][k] for r in rows),
            }
        )
    return {"gather_hit_stages.csv": stages, "gather_hit_capacity.csv": caps}


def run(root, paired, refs, full, published):
    cfg = read(root / parent.STUDY / "protocol.json")
    bank = root / "regional_fit/all/done.json"
    if (
        cfg["paired"] != digest(paired / "paired.json")
        or cfg["refs"] != digest(refs)
        or cfg["archives"] != {k: v for k, v in ARCHIVES.items() if k != parent.STUDY}
        or cfg["code"] != digest(Path(parent.__file__))
        or digest(bank) != pred.source.pred.dec.FIT
    ):
        raise ValueError("Parent drift")
    m = read(bank)
    m["flat_vocab"] = [q for block in m["vocab"] for q in block]
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "archives": ARCHIVES,
        "paired": cfg["paired"],
        "refs": cfg["refs"],
        "bank": digest(bank),
        "modules": [
            digest(Path(q.__file__))
            for q in (store, parent, pred, pred.axis, pred.source.vote, audit, pred.fit)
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
        lambda i, items, sig: evaluate(items, sig, pop[i - 1], m),
        tables,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "paired", "refs"):
        parser.add_argument(key, type=Path)
    for key in ("full", "published"):
        parser.add_argument("--" + key, action="store_true")
    run(**vars(parser.parse_args()))
