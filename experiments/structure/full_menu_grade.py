"""Measure complete-menu decisions using immutable plans and independent declarations."""

import argparse
import json
from pathlib import Path

from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import full_menu_draw as draw
from experiments.structure import grade_graph_confidence as last
from experiments.structure import local_graph_support as support

vote = draw.vote
grade = last.old.grade
store = vote.store
STUDY = "full_menu_grade"
ARCHIVES = {
    support.STUDY: "dbc92c2190f110d2cdbb8e6154a4a5e4e7062e4aefbd2da1d787a1985a2ae44c",
    **support.ARCHIVES,
}
ARMS = ("joint", *draw.ARMS)
FIELDS = last.old.FIELDS
GROUPS = {"all": 500, "unseen": 111, "novel": 42, "missing": 116, "novel_missing": 30}


def evaluate(items, sig, ref):
    new, local, old, *inputs = items
    if (
        any(r["input"][k] != sig[k] for r in (new, local, old) for k in vote.ARCHIVES)
        or local["input"][last.old.STUDY] != sig[last.old.STUDY]
    ):
        raise ValueError("Mismatched sources")
    original = vote.plans(inputs, sig)
    target = grade.old.structure(json.loads(ref["geometry_text"]))
    truth = grade.expected(*grade.reference(ref))
    prior = {}
    for k, v in original.items():
        z = grade.grade(v, target, truth)
        if any(z[f] != old["results"][k][f] for f in FIELDS):
            raise ValueError("Previous independent score drift")
        prior[k] = z
    missing = not any(v["incidence"] for v in prior.values())
    if missing != (local["status"] != "present") or set(new["plans"]) != set(draw.ARMS):
        raise ValueError("Different coverage")
    allowed = list(zip(*(v["picks"] for v in original.values()), strict=True))
    out = {}
    for k, v in {"joint": original["joint"], **new["plans"]}.items():
        z = grade.grade(v, target, truth)
        diff = (
            sum(a not in b for a, b in zip(v["picks"], allowed, strict=True))
            if z["valid"]
            else 0
        )
        if diff != new["outside"].get(k, 0) or (diff and k == "restricted"):
            raise ValueError("Unreported option")
        if z["incidence"] and not diff and local["status"] not in ("found", "present"):
            raise ValueError("Contradicts the local bound")
        out[k] = {
            **{m: z[m] for m in (*FIELDS, "failed", "hits", "complete")},
            "outside": int(diff > 0),
            "slots": diff,
            "new": int(missing and z["incidence"]),
            "lost": int(not missing and not z["incidence"]),
        }
    return {
        **{k: old[k] for k in ("group", "unseen", "novel")},
        "missing": missing,
        "novel_missing": bool(missing and old["novel"]),
        "results": out,
        "union": int(any(out[k]["new"] for k in draw.ARMS if k != "restricted")),
    }


def tables(rows):
    t = {}
    pairs = []
    for g, n in GROUPS.items():
        sub = [r for r in rows if g == "all" or r[g]]
        if len(sub) != n:
            raise ValueError("Cohort drift")
        for k in ARMS:
            t[g, k] = {
                "group": g,
                "arm": k,
                "n": n,
                **{
                    m: sum(r["results"][k][m] for r in sub)
                    for m in sub[0]["results"][k]
                },
            }
        if g in ("all", "novel", "unseen"):
            for k in ARMS:
                if k == "count":
                    continue
                diff = [
                    [r["results"]["count"][m] - r["results"][k][m] for m in FIELDS]
                    for r in sub
                ]
                pairs.extend(
                    {"group": g, "control": k, **s}
                    for s in last.old.intervals(sub, FIELDS, diff)
                )
    a, j = t["all", "count"], t["all", "joint"]
    go = (
        a["incidence"] >= 5 + j["incidence"]
        and a["oriented"] >= j["oriented"]
        and a["named"] >= j["named"]
        and t["novel", "count"]["incidence"] >= t["novel", "joint"]["incidence"]
        and a["incidence"] > t["all", "restricted"]["incidence"]
    )
    return {
        "full_menu_scores.csv": list(t.values()),
        "full_menu_pairs.csv": pairs,
        "full_menu_gate.csv": [
            {
                "draw": int(go),
                "any_new": sum(r["union"] for r in rows),
                "novel_new": sum(r["union"] * r["novel"] for r in rows),
            }
        ],
    }


def run(root, paired, refs, archive, full, published):
    ph = digest(paired / "paired.json")
    rh = digest(refs)
    for mod in (draw, support, last.old):
        cfg = read(root / mod.STUDY / "protocol.json")
        if (
            cfg["paired"] != ph
            or (mod != draw and cfg["refs"] != rh)
            or cfg["code"] != digest(Path(mod.__file__))
        ):
            raise ValueError("Unexpected inputs")
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(draw.SPEC),
        "archives": {draw.STUDY: archive, **ARCHIVES},
        "paired": ph,
        "refs": rh,
        "modules": [
            digest(Path(m.__file__))
            for m in (draw, vote, grade, store, support, last.old)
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
