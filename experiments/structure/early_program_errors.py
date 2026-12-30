"""Trace whole-program disagreement at fixed S324 addresses."""

import argparse
from pathlib import Path

from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import grade_count_conditioned as old
from experiments.structure import height_target_order as order
from sewable.gen.stitch_program import expand

store = old.store
audit = old.audit
STUDY = "early_program_errors"
SPEC = Path("docs/early-program-errors.md")
ARCHIVES = {
    old.STUDY: "8f09896981d111a1c258445c2cf9f233900ebf9f62ea88224c2f2b3b594a5d00",
    old.draw.STUDY: "7d4883e9a3fcd9cc07b747f3c99c553eb01f9dc455ae77fe6cba747d69127e03",
    old.past.STUDY: old.HISTORY,
    order.STUDY: "2779e55b7f2f4db1393f82878d94a60785714e588ec3540533568af7298298ca",
    **old.draw.ARCHIVES,
}
REASONS = ("incomplete", "totals", "positions", "side", "value", "correct")
KINDS = ("seam_equal", "ease", "gather")


def classify(counts):
    a = counts["all"]
    if not a["complete"]:
        return "incomplete"
    if any(counts[k]["target"] != counts[k]["pred"] for k in KINDS):
        return "totals"
    if a["kind"] != a["target"]:
        return "positions"
    if not a["full_side"]:
        return "side"
    return "correct" if a["full_rule"] else "value"


def evaluate(items, sig, ref):
    grade, row, history, top, *inputs = items
    if (
        any(grade["input"][k] != sig[k] for k in grade["input"])
        or any(row["input"][k] != sig[k] for k in old.draw.ARCHIVES)
        or any(
            top["input"][k] != sig[k] for k in ("height_draw", "draw_height_programs")
        )
        or any(grade[k] != top[k] for k in ("group", "unseen", "novel"))
    ):
        raise ValueError("Parent mismatch")
    plan, obj, _, aligned = old.draw.inputs(inputs, sig)
    tr = (
        history["proof"][inputs[0]["owners"]["coupled_image"]]
        if row["same"]
        else grade["proof"]["a"]
    )["initial"]["correspondence"]
    truth = audit.expected(*audit.reference(ref))

    def score(ops):
        return audit.score(truth, obj["stitches"], expand(obj, ops), tr)

    counts = score(aligned)
    a = counts["all"]
    aa = grade["scores"]["aa"]["final"]
    if (a["match"], a["complete"], a["full_rule"], a["three"]) != (
        aa["matched"],
        aa["complete"],
        aa["full_rule"],
        aa["hits"],
    ) or aa["joint"] != a["full_rule"]:
        raise ValueError("Failed AA reproduction")
    h = score(plan["operations"])["all"]["full_rule"]
    if h != grade["scores"]["ah"]["final"]["full_rule"]:
        raise ValueError("Failed AH reproduction")
    m = score(plan["mode"])["all"]["full_rule"]
    return {
        **{k: grade[k] for k in ("group", "unseen", "novel")},
        "category": top["category"],
        "reason": classify(counts),
        "height": h,
        "mode": m,
        "either": max(h, m),
        "wrong": a["target"] - a["three"],
        **{k: counts[k]["target"] - counts[k]["three"] for k in KINDS},
    }


def tables(rows):
    stages = []
    roles = []
    for g, n in order.prior.SUPPORT.items():
        pop = [r for r in rows if g == "all" or r[g]]
        if len(pop) != n:
            raise ValueError("Population")
        for cat in order.BINS:
            sub = [r for r in pop if r["category"] == cat]
            stages.append(
                {
                    "group": g,
                    "category": cat,
                    "n": len(sub),
                    **{k: sum(r["reason"] == k for r in sub) for k in REASONS},
                }
            )
        for k in REASONS[1:]:
            seq = [r for r in pop if r["reason"] == k]
            roles.append(
                {
                    "group": g,
                    "reason": k,
                    "n": len(seq),
                    **{
                        m: sum(r[m] for r in seq)
                        for m in ("height", "mode", "either", "wrong", *KINDS)
                    },
                    **{m + "_designs": sum(r[m] > 0 for r in seq) for m in KINDS},
                }
            )
    return {"early_program_stages.csv": stages, "early_program_roles.csv": roles}


def run(root, paired, refs, full, published):
    cfg = read(root / old.STUDY / "protocol.json")
    if cfg["paired"] != digest(paired / "paired.json") or cfg["refs"] != digest(refs):
        raise ValueError("Pairing mismatch")
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "archives": ARCHIVES,
        "paired": cfg["paired"],
        "refs": cfg["refs"],
        "modules": [digest(Path(m.__file__)) for m in (old, old.draw, order, store)],
        "helpers": signature(
            (
                "grade_neutral_joint",
                "score_rule_recovery",
                "score_stitch_program",
                "score_coupled_images",
            )
        ),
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
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
