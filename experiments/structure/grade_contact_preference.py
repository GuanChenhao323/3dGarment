"""Audit frozen assembly rankings against independent reference structures."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from check_plan_evidence import render
from cluster_plan_rules import cluster
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort

from experiments.structure import fit_contact_preference as src
from experiments.structure import grade_port_drift as drift
from experiments.structure import grade_port_prevalence as prev
from experiments.structure import neighborhood_exact as verify
from sewable.gen.stitch_program import compact

SHADOW = "b091afd5821fa1f8d160b256240fd3de5fb629854f8c0a4f1612fb4c35e72375"
FIT = "7dddcbe9eb2d58afd2980ab0b3f8548f2c8d92ac0d8a7e033717ba1ff3bdd48e"
PRED = "614be0c031de91087f6e75daa88dcf42f85b7650ac45ea5a70e309172e9c63ed"
base = src.base
g = verify.g
STUDY = src.STUDY + "_grade"
CONTROL = {
    "all": (317, 185, 428, 29),
    "unseen": (26, 3, 65, 15),
    "novel": (4, 1, 16, 7),
}


def protocol(features, paired, refs):
    return {
        "code": digest(Path(__file__)),
        "prediction": src.protocol(features, paired, SHADOW, FIT),
        "checker": verify.protocol(features, paired, refs),
        "inputs": [PRED, prev.PRIOR, verify.prev.PRIOR, drift.SOURCE],
    }


def grade(chosen, keys, t, role):
    return {
        m: {
            "graph": int(keys[j][0] == t[0]),
            "contour": int(keys[j] == t),
            "changed": int(j != chosen["old"]),
            "recovered": int(keys[j][0] == t[0] and role),
        }
        for m, j in chosen.items()
    }


def rows(features, root, paired, refs, ids):
    proposals = src.src.archive(
        root, src.src.STUDY, src.src.protocol(features, paired), src.DEV
    )
    ranked = src.src.archive(
        root, src.STUDY, src.protocol(features, paired, SHADOW, FIT), PRED
    )
    prior = g.sp.verify(root / verify.STUDY, prev.PRIOR)
    support = g.sp.verify(root / verify.prev.prev.STUDY, verify.prev.PRIOR)
    groups = g.sp.verify(root / drift.grade.STUDY, drift.SOURCE)
    for archive, module in (
        (prior, verify),
        (support, verify.prev.prev),
        (groups, drift.grade),
    ):
        if read(archive[0] / "protocol.json") != module.protocol(
            features, paired, refs
        ):
            raise ValueError("Reference drift")
    truth = cohort(paired, refs)
    for i in ids:
        f = f"case_{i:03d}.json"
        archives = (ranked, proposals, prior, support, groups)
        a, b, c, d, e = [checked(*v, i) for v in archives]
        if a["input"] != proposals[1][f] or c["input"][0] != a["input"]:
            raise ValueError("Wrong candidates")
        if any(c[k] != d[k] or c[k] != e[k] for k in ("novel", "unseen")):
            raise ValueError("Split mismatch")
        v = a["chosen"]
        candidates = src.ranker.representatives(b)[0]
        if (
            candidates != a["ids"]
            or v["old"] != b["old"]
            or set(v) != set(src.METHODS)
            or not set(v.values()).issubset(candidates)
        ):
            raise ValueError("Invalid selection")
        cat = verify.Refined()
        target = cat.index(
            verify.selected.old.structure(json.loads(truth[i - 1]["geometry_text"]))
        )
        keys = {
            j: cat.index(verify.selected.layout.layout(b["items"][j]["plan"]))
            for j in candidates
        }
        seen = {k[0] for k in keys.values()}
        baseline = c["scores"]["neighborhood"]
        ref = d["scores"]["typed"]["named"]
        role = ref["role"]
        scores = grade(v, keys, target, role)
        if (
            len(seen) != len(keys)
            or len(keys) != baseline["graphs"]
            or int(target[0] in seen) != ref["unsigned"]
            or ref["unsigned"] != baseline["available"]
            or scores["old"]["graph"] != baseline["old"]
            or scores["old"]["contour"] != baseline["old_contour"]
        ):
            raise ValueError("Bound or baseline drift")
        yield {
            "rank": i,
            "input": [x[1][f] for x in archives],
            "novel": c["novel"],
            "unseen": c["unseen"],
            "group": e["group"],
            "available": ref["unsigned"],
            "role": role,
            "scores": scores,
        }


def gate(a, b):
    return int(
        b["local"]["graph"] >= b["old"]["graph"] + 2
        and b["local"]["graph"] > max(b[m]["graph"] for m in ("base", "shift"))
        and a["local"]["graph"] > a["shuffle"]["graph"]
        and all(a["local"][k] >= a["old"][k] for k in ("graph", "contour"))
    )


def contrasts(part, tag):
    pairs = [(m, "old") for m in src.METHODS[1:]] + [
        ("local", m) for m in ("base", "shift", "shuffle")
    ]
    specs = [(a, b, k) for a, b in pairs for k in ("graph", "contour")]
    delta = np.array(
        [[r["scores"][a][k] - r["scores"][b][k] for a, b, k in specs] for r in part]
    )
    stats = cluster([r["group"] for r in part], delta)
    return [
        {
            "support": tag,
            "method": a,
            "control": b,
            "metric": k,
            "n": len(part),
            "gain": int(sum(x > 0)),
            "loss": int(sum(x < 0)),
            **s,
        }
        for (a, b, k), x, s in zip(specs, delta.T, stats, strict=True)
    ]


def tables(result):
    totals = []
    paired = []
    lookup = {}
    for tag, n in g.TAGS.items():
        part = [r for r in result if tag == "all" or r[tag]]
        if len(part) != n:
            raise ValueError("Denominator drift")
        lookup[tag] = {}
        for m in src.METHODS:
            scores = [r["scores"][m] for r in part]
            row = {
                "support": tag,
                "method": m,
                "n": n,
                "available": sum(r["available"] for r in part),
                "role": sum(r["role"] for r in part),
                **{k: sum(s[k] for s in scores) for k in scores[0]},
            }
            lookup[tag][m] = row
            totals.append(row)
        if (
            tuple(
                lookup[tag]["old"][k] for k in ("graph", "contour", "available", "role")
            )
            != CONTROL[tag]
        ):
            raise ValueError("Prior totals drift")
        paired.extend(contrasts(part, tag))
    return {
        "contact_preference.csv": totals,
        "contact_preference_pairs.csv": paired,
        "contact_preference_gate.csv": [
            {"advance": gate(lookup["all"], lookup["novel"])}
        ],
    }


def training(features, root, paired):
    shadow = src.src.archive(
        root, src.shadow.STUDY, src.shadow.protocol(features, paired), SHADOW
    )
    fit = src.src.archive(root, src.TRAIN, src.protocol(features, paired, SHADOW), FIT)
    data = read(fit[0] / "fit_all.json")
    if len(shadow[1]) != src.shadow.N or len(fit[1]) != src.shadow.N + 1:
        raise ValueError("Incomplete fit")
    rows = []
    for i in range(1, 1 + src.shadow.N):
        a = checked(*fit, i)
        if a["input"] != shadow[1][f"case_{i:03d}.json"] or not -1 <= a[
            "positive"
        ] < len(a["ids"]):
            raise ValueError("Wrong training source")
        rows.append(a)
    count = src.counts(rows)
    pairs = sum(len(a["ids"]) - 1 for a in rows if a["positive"] >= 0)
    if data["counts"] != count or any(
        p["pairs"] != pairs for p in data["params"].values()
    ):
        raise ValueError("Loss support drift")
    return [
        {
            **r,
            "novel": r["novel"] if r["novel"] is not None else "all",
            "pairs": sum(
                len(a["ids"]) - 1
                for a in rows
                if a["positive"] >= 0
                and (r["novel"] is None or a["novel"] == r["novel"])
            ),
        }
        for r in count
    ]


def run(features, root, paired, refs, first, published):
    private(root)
    torch.set_num_threads(1)
    if first and published:
        raise ValueError("Full replay only")
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = protocol(features, paired, refs)
    if first:
        record_json(out / "protocol.json", stamp)
    else:
        base.check(out, "first")
        if read(out / "protocol.json") != stamp:
            raise ValueError("Changed protocol")
    if published:
        base.check(out, "all")
    part = "first" if first else "all"
    ids = PILOT if first else range(1, 501)
    result = []
    files = {}
    for i, r in zip(ids, rows(features, root, paired, refs, ids), strict=True):
        f = out / f"case_{i:03d}.json"
        if i != r["rank"]:
            raise ValueError("Wrong rank")
        obj = json.loads(compact({**r, "source": digest(out / "protocol.json")}))
        if published or (not first and i in PILOT):
            if read(f) != obj:
                raise ValueError("Evidence drift")
        else:
            record_json(f, obj)
        files[f.name] = digest(f)
        result.append(r)
        if i % 50 == 0:
            print(i, flush=True)
    if not any(r["scores"] for r in result):
        raise ValueError("No parent")
    reports = {} if first else tables(result)
    if not first:
        reports["contact_preference_training.csv"] = training(features, root, paired)
    if not published:
        finish(out, part, files, reports)
    for name, table in reports.items():
        if render(table) != (out / part / name).read_bytes() or (
            published and render(table) != Path("reports", name).read_bytes()
        ):
            raise ValueError("Report drift")
    print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
