"""Compare minimum training sources, reciprocal local choices and spatial cuts."""

import argparse
from pathlib import Path

from audit_dictionary_numbers import PARENT
from predict_stitch_program import digest, read
from seam_fragments import signature
from train_panel_rebalance import ORIGINAL

from experiments.structure import draw_supervision as store
from experiments.structure import local_parent_programs as model

STUDY = "local_parent_support"
SPEC = Path("docs/local-parent-support.md")
FIT = "66a8adeb24bbda69c847c551ef7515dbf441fe3adb7f59a4568650738835ad4a"
ARCHIVES = {
    "typed_vocabulary_limit": PARENT,
    "composition_bound": "3789f388e14fe163b7f50ae4e24dfb538841754a56f28b119b98787c037fa143",
}


def tally(rows):
    scores = []
    pairs = []
    for tag, n in (("all", 500), ("unseen", 111), ("novel", 42)):
        group = [r for r in rows if tag == "all" or r[tag]]
        if len(group) != n:
            raise ValueError("Cohort changed")
        for p in model.LEVEL:
            vals = [r["result"][p] for r in group]
            sizes = [len(z["free"]["parents"]) if z else 0 for z in vals]
            a = sum("exchange" in z for z in vals)
            b = sum("regional" in z for z in vals)
            scores.append(
                {
                    "group": tag,
                    "policy": p,
                    "n": n,
                    "missing": sizes.count(0),
                    "one": sizes.count(1),
                    "two": sizes.count(2),
                    "three": sizes.count(3),
                    "four_plus": sum(v >= 4 for v in sizes),
                    "max": max(sizes),
                    "free": n - sizes.count(0),
                    "exchange": a,
                    "lost_complement": sizes.count(1) + sizes.count(2) - a,
                }
            )
            if tag == "novel":
                pairs.append(
                    {
                        "policy": p,
                        "n": n,
                        "regional": b,
                        "local_gain": a - b,
                        "exchange": a,
                        "free_two": sizes.count(2),
                        "more_sources": sum(v > 2 for v in sizes),
                        "free": n - sizes.count(0),
                    }
                )
    s = {r["policy"]: r for r in pairs}
    x = s["shared"]
    return {
        "parent_support.csv": scores,
        "parent_novel.csv": pairs,
        "parent_gate.csv": [
            {
                "two_parent": int(x["exchange"] >= 21 and x["local_gain"] >= 5),
                "multi_parent": int(
                    x["free"] >= 21 > x["exchange"] and x["more_sources"] >= 5
                ),
            }
        ],
    }


def check(results, old, novel):
    for key, level in (("structure", 1), ("role", 3), ("median", 4)):
        if bool(results[key]) != (old >= level):
            raise ValueError(f"Inconsistent {key} support at level {old}")
    for label in ("regional", "exchange", "free"):
        a, b, c, d, e = [label in results[k] for k in model.LEVEL]
        if not max(c, d) <= e <= b <= a:
            raise ValueError("Inconsistent nesting")
    for z in results.values():
        if not z:
            continue
        n = len(z["free"]["parents"])
        if "exchange" in z and n > 2 or novel and n == 1:
            raise ValueError("Impossible source count")


def run(data, root, paired, refs, full, published):
    store.old.private(root)
    fit = root / "typed_fit"
    spec = read(fit / "protocol.json")
    meta = read(fit / "all/done.json")
    where = root / "composition_fit/all/done.json"
    old = read(root / "typed_vocabulary_limit/protocol.json")
    if (
        digest(fit / "protocol.json") != meta["source"]
        or digest(fit / "all/done.json") != ORIGINAL
        or digest(where) != FIT
        or digest(data / "protocol.json") != spec["original"]["data"]
        or digest(paired / "paired.json") != old["paired"]
        or digest(refs) != old["refs"]
    ):
        raise ValueError("Unsealed parents")
    tag = {
        "archives": ARCHIVES,
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "fit": FIT,
        "origin": ORIGINAL,
        "paired": old["paired"],
        "refs": old["refs"],
        "modules": [digest(Path(v.__file__)) for v in (model, model.pc, store)],
        "helpers": signature(
            (
                "ordered_dictionary",
                "dictionary_support",
                "audit_dictionary_scale",
                "audit_ordered_instructions",
                "audit_realized_graphs",
                "read_bundle_roles",
                "score_rule_recovery",
                "boundary_bundles",
                "train_typed_links",
                "score_stitch_program",
                "anonymous_pattern",
            )
        ),
    }
    if full:
        store.old.base.check(root / STUDY, "first")
    pop = store.old.cohort(paired, refs)
    lib = model.training(data, paired, meta, old["paired"], read(where)["bands"])
    print("training index verified", flush=True)

    def process(i, items, sig):
        baseline, spatial = items
        novel = spatial["novel"]
        if baseline["novel"] != novel:
            raise ValueError("Subset drift")
        results = model.analyze(lib, pop[i - 1], novel)
        check(results, baseline["result"]["identity"]["level"], novel)
        if (
            novel
            and "regional" in results["structure"]
            and not any("named" in z["witness"] for z in spatial["cuts"].values())
        ):
            raise ValueError("Missed regional graph")
        return {"novel": novel, "unseen": baseline["unseen"], "result": results}

    if not full:
        arc = {k: store.old.bind(root / k, h) for k, h in ARCHIVES.items()}
        tested = 0
        for i in range(1, 501):
            items = [store.old.checked(root / k, idx, i) for k, idx in arc.items()]
            if items[-1]["novel"]:
                process(i, items, None)
                tested += 1
                if tested == 4:
                    break
        if tested != 4:
            raise ValueError("Novel pilot missing")
    store.stage(root, STUDY, tag, full, published, process, tally)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "root", "paired", "refs"):
        p.add_argument(name, type=Path)
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
