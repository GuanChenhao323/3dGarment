"""Separate consensus recovery from the reference-assisted ceiling of five plans."""

import argparse
import json
from pathlib import Path

from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import early_program_errors as early
from experiments.structure import grade_boundary_energy as boundary
from experiments.structure import grade_height_routing as grade
from experiments.structure import graph_proposal_vote as vote
from experiments.structure.grade_supervision import paired as intervals

store = vote.store
STUDY = "grade_graph_proposals"
ARCHIVES = {
    **vote.ARCHIVES,
    grade.STUDY: "b2fbdc4f3a93795b56bc64eeedcfd40e244beb21aa37e10abcf151eaa4830a0f",
    boundary.STUDY: "7168ea81ebfc64518c4fbe9363a3967f46901ada5c316dfb5585a297066cd55c",
    early.STUDY: "efa398d65a74511aced697ada2fd879123e3881198322ea9ebd46eff6b56ee07",
}
FIELDS = ("stitches", *vote.LEVELS, "named")
GROUPS = {
    "all": 500,
    "unseen": 111,
    "novel": 42,
    "incompatible": 169,
    "assignment": 138,
    "complete": 193,
}


def evaluate(items, sig, ref):
    selected, base, extra, h, b, a = items
    if (
        selected["input"] != {k: sig[k] for k in vote.ARCHIVES}
        or h["input"][0] != sig["height_draw"]
        or any(b["input"][k] != sig[k] for k in vote.ARCHIVES)
        or any(h[k] != b[k] or h[k] != a[k] for k in ("unseen", "novel", "group"))
    ):
        raise ValueError("Different proposal or design")
    target = grade.old.structure(json.loads(ref["geometry_text"]))
    truth = grade.expected(*grade.reference(ref))
    out = {}
    for k, v in vote.plans([base, extra], sig).items():
        z = grade.grade(v, target, truth)
        record = (b if k in ("joint", "marginal") else h)["outputs"][k]
        if any(z[m] != record[m] for m in FIELDS):
            raise ValueError("Archived scores changed")
        out[k] = {m: z[m] for m in FIELDS}
    out["any"] = {m: max(r[m] for r in out.values()) for m in FIELDS}
    out["vote"] = (
        out[selected["pick"]] if selected["pick"] else dict.fromkeys(FIELDS, 0)
    )
    incomplete = a["reason"] == "incomplete"
    impossible = not out["height"]["incidence"]
    if impossible and not incomplete:
        raise ValueError("Invalid assignment")
    return {
        **{k: a[k] for k in ("group", "unseen", "novel")},
        "incompatible": impossible,
        "complete": not incomplete,
        "assignment": incomplete and not impossible,
        "results": out,
        "pick": selected["pick"],
    }


def tables(rows):
    scores = {}
    pairs = []
    for g, n in GROUPS.items():
        sub = [r for r in rows if g == "all" or r[g]]
        if len(sub) != n:
            raise ValueError("Population changed")
        for k in (*vote.MODELS, "vote", "any"):
            scores[g, k] = {
                "group": g,
                "arm": k,
                "n": n,
                "selected": sum(r["pick"] == k for r in sub),
                **{m: sum(r["results"][k][m] for r in sub) for m in FIELDS},
            }
        if g in ("all", "unseen", "novel"):
            diff = [
                [r["results"]["vote"][m] - r["results"]["height"][m] for m in FIELDS]
                for r in sub
            ]
            pairs.extend({"group": g, **s} for s in intervals(sub, FIELDS, diff))
    v, h = (scores["all", k] for k in ("vote", "height"))
    go = (
        v["incidence"] >= h["incidence"] + 10
        and all(v[k] >= h[k] for k in ("oriented", "named"))
        and scores["novel", "vote"]["incidence"]
        >= scores["novel", "height"]["incidence"]
    )
    gap = scores["incompatible", "any"]["incidence"]
    return {
        "proposal_vote_scores.csv": list(scores.values()),
        "proposal_vote_pairs.csv": pairs,
        "proposal_vote_gate.csv": [
            {
                "draw": int(go),
                "available": gap,
                "selector": int(not go and gap >= 25),
                "diversify": int(not go and gap < 25),
            }
        ],
    }


def run(root, paired, refs, archive, full, published):
    ph = digest(paired / "paired.json")
    rh = digest(refs)
    for mod in (vote, grade, boundary, early):
        cfg = read(root / mod.STUDY / "protocol.json")
        if (
            cfg["paired"] != ph
            or (mod != vote and cfg["refs"] != rh)
            or cfg["code"] != digest(Path(mod.__file__))
        ):
            raise ValueError("Source changed")
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(vote.SPEC),
        "archives": {vote.STUDY: archive, **ARCHIVES},
        "paired": ph,
        "refs": rh,
        "modules": [
            digest(Path(m.__file__)) for m in (store, vote, grade, boundary, early)
        ],
        "helpers": signature(
            (
                "grade_typed_links",
                "score_rule_recovery",
                "score_stitch_program",
                "grade_conditional_links",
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
    p.add_argument("archive")
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
