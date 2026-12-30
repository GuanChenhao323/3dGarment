"""Follow the same sealed proposals through final geometry by training support."""

import argparse
from pathlib import Path

from predict_stitch_program import digest

from experiments.structure import connectivity_levels as base
from experiments.structure import joint_initial_cut as cut

store = base.store
STUDY = "connectivity_geometry"
SPEC = Path("docs/connectivity-geometry.md")
ARCHIVES = {
    base.STUDY: "ece63acef2507660a80b7493d72544a7ca1311b0a18a97ecd79efac685fd9bad",
    cut.prior.STUDY: cut.SCORES,
    cut.GRADE: "65f1e2694ada243f4eb168da506c7ad3eb886db37b982209b848bcc10963dbfe",
}
ARMS = ("raw", "ae", "am", "aa", "ma", "free", "ga", "gm")
GROUPS = {
    "all": 500,
    "novel": 42,
    "external_new": 14,
    "self_new": 19,
    "multiple_new": 9,
    "familiar": 458,
}
FIELDS = (
    "complete",
    "t1_fail",
    "t2",
    "strict",
    "full_rule",
    "self_pass",
    "verified",
    "joint",
    "generation_rejected",
    "solver_failed",
    "iou_ppm",
    "f1_ppm",
    "cd_um",
)


def subset(s):
    if not s["external"]:
        return "external_new"
    if not s["self_contacts"]:
        return "self_new"
    if not s["incidence"]:
        return "multiple_new"
    return "familiar"


def evaluate(i, items, sig):
    support, original, protected = items
    k = base.pred.prior.STUDY
    if (
        original["input"][k] != support["input"][k]
        or protected["input"][cut.prior.STUDY] != sig[cut.prior.STUDY]
        or any(
            original[x] != support[x] or protected[x] != support[x]
            for x in ("novel", "unseen")
        )
    ):
        raise ValueError("Image drift")
    levels = support["results"]
    group = subset(levels["training"])
    if support["novel"] != (group != "familiar"):
        raise ValueError("Inconsistent stratum")
    scores = {"raw": original["scores"]["aa"]["raw"]}
    for arm in ARMS[1:]:
        if arm in cut.ARMS:
            src = cut.ARMS[arm]
            use = "free" if protected["switches"][src] else src
        else:
            use = arm
        z = original["scores"][use]["final"]
        if arm in protected["scores"] and protected["scores"][arm] != z:
            raise ValueError("Changed routing")
        scores[arm] = z
    return {
        "category": group,
        "structure": levels["joint"],
        "scores": {k: {m: z[m] for m in FIELDS} for k, z in scores.items()},
    }


def tables(rows):
    out = []
    for group, n in GROUPS.items():
        sub = [
            r
            for r in rows
            if group == "all"
            or r["category"] == group
            or (group == "novel" and r["category"] != "familiar")
        ]
        if len(sub) != n:
            raise ValueError("Wrong stratum")
        for k in ARMS:
            stats = {m: sum(r["scores"][k][m] for r in sub) for m in FIELDS}
            for m in ("incidence", "oriented", "exact"):
                stats[m] = sum(r["structure"][m] for r in sub)
                stats["joint_" + m] = sum(
                    r["scores"][k]["joint"] * r["structure"][m] for r in sub
                )
            out.append({"group": group, "arm": k, "n": n, **stats})
    return {"connectivity_geometry.csv": out}


def run(root, full, published):
    if full:
        store.old.base.check(root / STUDY, "first")
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "archives": ARCHIVES,
        "modules": [digest(Path(x.__file__)) for x in (base, cut, store)],
    }
    store.stage(root, STUDY, tag, full, published, evaluate, tables)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
