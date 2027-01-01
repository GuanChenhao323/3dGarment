"""Bound signed program recovery by legal vectors on each predicted bundle."""

import argparse
import json
from pathlib import Path

import audit_ordered_instructions as ordered
import numpy as np
from audit_seam_menus import maps
from predict_stitch_program import digest, read
from read_bundle_roles import emit
from seam_fragments import signature

from experiments.structure import grade_count_transitions as prior
from experiments.structure import transition_instructions as old
from experiments.structure.grade_transition_votes import GRADE
from experiments.structure.transition_votes import DRAW

STUDY = "transition_vocabulary"
SPEC = Path("docs/transition-vocabulary.md")
READERS = ("mode", "operations", "menu")
MODES = ("sewn", "exact")
pred = prior.pred


RECORD = "a4c8ab990bd7f7a050d771bc32167ddae4a20b16bcd832e3a1dd291baa3ce75c"


def options(v, data, lookup):
    first = {tuple(sorted((a, b))): (a, i) for i, (a, b, _) in enumerate(data[1])}
    out = []
    for j, p in enumerate(v["picks"]):
        if not p or (j, p) not in lookup:
            continue
        links, entries = lookup[j, p]
        pos = [first[e] for e in links]
        candidates = []
        for types, logs, _ in entries:
            candidates.append(
                [
                    emit((c - 2 if c > 4 else c, z), 0)
                    for c, z in zip(types, logs, strict=True)
                ]
            )
        forced = []
        for k in READERS[:2]:
            acts = [v[k][i] for _, i in pos]
            forced.append(candidates.index(acts))
        out.append(
            (
                [u for u, _ in pos],
                [
                    [
                        ("seam_equal", False, None, None)
                        if op == 0
                        else (op[0], op[1] == 0, op[2], None)
                        for op in row
                    ]
                    for row in candidates
                ],
                forced,
            )
        )
    if sum(len(r[0]) for r in out) != len(first):
        raise ValueError("Missing command")
    return out


def per_map(mapping, target, groups):
    level = np.full(3, 4)
    for nodes, rows, forced in groups:
        if nodes[0] not in mapping:
            continue
        scores = [
            min(
                ordered.quality(op, target[mapping[u]][3])
                for u, op in zip(nodes, row, strict=True)
            )
            for row in rows
        ]
        level = np.minimum(level, [scores[forced[0]], scores[forced[1]], max(scores)])
    return level


def measure(v, r, targets, lookup):
    if not r.get("oriented"):
        return {m: {k: 0 for k in READERS} for m in MODES}
    data = ordered.named(v)
    groups = options(v, data, lookup)
    blank = ordered.annotated(data, ops=v["operations"])
    result = {}
    for m in MODES:
        parts = ordered.rings(blank, m == "sewn")
        target = targets[m]
        mat = np.zeros((len(parts), len(target), 3), dtype=int)
        if len(parts) == len(target):
            for i, a in enumerate(parts):
                for j, b in enumerate(target):
                    for mapping in maps(a, b):
                        mat[i, j] = np.maximum(mat[i, j], per_map(mapping, b, groups))
            levels = [ordered.bottleneck(mat[:, :, q]) for q in range(3)]
        else:
            levels = [0] * 3
        if bool(levels[2]) != bool(r["oriented" if m == "sewn" else "exact"]) or levels[
            2
        ] < max(levels[:2]):
            raise ValueError("Invalid correspondence")
        result[m] = dict(zip(READERS, levels, strict=True))
    return result


def assess(items, sig, ref, lookup):
    d, h, g, prev = items
    if any(prev["input"][k] != sig[k] for k in prev["input"]):
        raise ValueError("Unpaired S458")
    raw = pred.pred.base.STUDY
    if (
        d["input"][raw] != sig[raw]
        or g["input"][raw] != sig[raw]
        or g["input"][pred.STUDY] != sig[pred.STUDY]
    ):
        raise ValueError("Wrong images")
    target = ordered.annotated(
        ordered.structure(json.loads(ref["geometry_text"])),
        truth=ordered.expected(*ordered.reference(ref)),
    )
    targets = {m: ordered.rings(target, m == "sewn") for m in MODES}
    ids = [d["choices"].index(a) for a in d["order"]["whole"][:3]]
    first = measure(h["plans"]["height"], g["height"], targets, lookup)
    all_plans = [first] + [
        measure(d["plans"][i], g["events"][i], targets, lookup) for i in ids
    ]
    whole = {m: {k: max(a[m][k] for a in all_plans) for k in READERS} for m in MODES}
    result = g["results"]["whole"]
    if any(
        int(whole[m]["menu"] > 0) != result["oriented" if m == "sewn" else "exact"]
        for m in MODES
    ):
        raise ValueError("Lost structural coverage")
    for k in READERS[:2]:
        for m in MODES:
            if (
                prev["height"][m][k] != first[m][k]
                or prev["whole"][m][k] != whole[m][k]
            ):
                raise ValueError("S458 mismatch")
    return {
        **{k: g[k] for k in ("unseen", "novel", "missing")},
        "height": first,
        "whole": whole,
        "gains": result["added"],
        "graphs": {"height": g["height"]["incidence"], "whole": result["incidence"]},
    }


def tables(rows):
    counts = []

    for g, n in (("all", 500), ("unseen", 111), ("novel", 42), ("missing", 26)):
        sub = [r for r in rows if g == "all" or r[g]]
        if len(sub) != n:
            raise ValueError("Wrong cohort")
        for arm in ("height", "whole", "gains"):
            v = [r for r in sub if r["gains"]] if arm == "gains" else sub
            policy = "whole" if arm == "gains" else arm
            for m in MODES:
                key = {"group": g, "pool": arm, "resolution": m, "n": len(v)}
                for k in READERS:
                    levels = [r[policy][m][k] for r in v]
                    counts.append(
                        {
                            **key,
                            "reader": k,
                            "graph": sum(r["graphs"][policy] for r in v),
                            **{
                                label: sum(x >= j for x in levels)
                                for j, label in enumerate(ordered.STAGES, 1)
                            },
                        }
                    )
    return {"transition_vocabulary.csv": counts}


def run(root, paired, refs, full, published):
    cfg = read(root / prior.STUDY / "protocol.json")
    if not (
        cfg["paired"] == digest(paired / "paired.json")
        and cfg["refs"] == digest(refs)
        and cfg["code"] == digest(Path(prior.__file__))
        and cfg["archives"][pred.STUDY] == DRAW
    ):
        raise ValueError("Input drift")
    path = root / "regional_fit/all/done.json"
    if digest(path) != pred.pred.base.fit.FIT:
        raise ValueError("Vocabulary drift")
    data = read(path)
    lookup = {}
    cursor = 0
    for j, (key, vs) in enumerate(zip(data["keys"], data["vocab"], strict=True)):
        for p, v in enumerate(vs):
            if len(key) == 2 and p:
                links = [((key[0], i), (key[1], k)) for i, k, _ in v]
                lookup[j, p] = (links, data["bank"][cursor])
            cursor += 1
    cohort = ordered.cohort(paired, refs)
    tag = {
        "spec": digest(SPEC),
        "code": digest(Path(__file__)),
        "paired": cfg["paired"],
        "refs": cfg["refs"],
        "archives": {
            pred.STUDY: DRAW,
            pred.pred.base.STUDY: pred.pred.CONTROL,
            prior.STUDY: GRADE,
            old.STUDY: RECORD,
        },
        "modules": [digest(Path(v.__file__)) for v in (prior, pred, pred.store, old)],
        "helpers": signature(
            (
                "audit_seam_menus",
                "read_bundle_roles",
                "audit_ordered_instructions",
                "audit_realized_graphs",
                "score_coupled_images",
                "score_rule_recovery",
                "score_stitch_program",
                "stitch_topology",
            )
        ),
    }
    if full:
        pred.store.old.base.check(root / STUDY, "first")
    pred.store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: assess(items, sig, cohort[i - 1], lookup),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
