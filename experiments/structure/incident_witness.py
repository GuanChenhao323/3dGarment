"""Measure replacement costs for fixed predicted operations with reference assistance."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from audit_seam_menus import maps
from predict_stitch_program import digest, read
from scipy.optimize import linear_sum_assignment

from experiments.structure import incident_amounts as draw
from experiments.structure import transition_amounts as measure

SPEC = Path("docs/incident-witness.md")
STUDY = "incident_witness"
ARMS = ("pair", "incident")
MODES = ("three", "local", "shared", "relaxed")
ordered = measure.ordered
store = draw.store


def mark(op):
    if op == 0:
        return ("seam_equal", False, None, None)
    return (op[0], op[1] == 0, op[2], None)


def groups_for(p, q, d, c, arm, lookup):
    (links, values), offsets = lookup
    data = ordered.named(p)
    address = {
        (offsets[j] + x): (j, x) for j, x in enumerate(p["picks"]) if (j, x) in links
    }
    groups = {}
    for k, (nodes, options, _) in zip(
        address.values(), measure.base.options(p, data, links), strict=True
    ):
        groups[k] = (nodes, options)
    result = []
    for r, j in zip(q["rows"], d["choices"][arm], strict=True):
        k = address.pop(r["idx"])
        nodes, options = groups[k]
        acts = [
            [mark(c[arm + "_" + source][i]) for i in r["slots"]]
            for source in draw.SOURCES
        ]
        if nodes != [data[1][i][0] for i in r["slots"]] or options[j] != acts[0]:
            raise ValueError("Bundle order or median changed")
        alt = [
            (o, v)
            for i, (o, v) in enumerate(zip(options, values[k], strict=True))
            if i != j and [x[:2] for x in o] == [x[:2] for x in options[j]]
        ]
        result.append((nodes, acts, values[k][j], alt))
    if address:
        raise ValueError("Missing bundles")
    return result


def hit(row, truth):
    return all(ordered.quality(x, y) == 4 for x, y in zip(row, truth, strict=True))


def cost(m, b, groups):
    z = np.zeros(len(MODES) + 1)
    for nodes, (median, image, layout), choices, alt in groups:
        if nodes[0] not in m:
            continue
        truth = [b[m[x]][3] for x in nodes]
        if min(ordered.quality(x, y) for x, y in zip(layout, truth, strict=True)) < 3:
            return np.full_like(z, np.inf)
        if hit(layout, truth):
            # For local support all bundles must have a local witness,
            # including the bundles that Layout got right using a shared pool.
            if measure.levels(median, truth, choices)[2] != 4:
                z[2] = np.inf
            continue
        levels = measure.levels(median, truth, choices)
        shared = levels[4] == 4
        relaxed = shared or any(measure.levels(o, truth, v)[4] == 4 for o, v in alt)
        z += np.where(
            [
                True,
                levels[0] == 4 or hit(image, truth),
                levels[2] == 4,
                shared,
                relaxed,
            ],
            1,
            np.inf,
        )
    return z


def assign(mat):
    out = []
    for a in mat:
        try:
            out.append(int(a[linear_sum_assignment(a)].sum()))
        except ValueError:
            out.append(None)
    return out


def audit(parts, targets, groups, signed):
    if len(parts) != len(targets):
        raise ValueError("Not a direction pass")
    mat = np.full((len(MODES) + 1, len(parts), len(parts)), np.inf)
    for i, a in enumerate(parts):
        for j, b in enumerate(targets):
            for m in maps(a, b):
                mat[:, i, j] = np.minimum(mat[:, i, j], cost(m, b, groups))
    minimum, three, local, shared, relaxed = assign(mat)
    if (
        minimum is None
        or (minimum == 0) != bool(signed)
        or (shared == 0) != bool(signed)
    ):
        raise ValueError("Archived result changed")
    if (three is not None or local is not None) and shared is None:
        raise ValueError("Lost training support")
    if shared is not None and (relaxed is None or relaxed > shared):
        raise ValueError("Invalid relaxation")
    return {
        "misses": minimum,
        "three": three,
        "local": local,
        "shared": shared,
        "relaxed": relaxed,
    }


def evaluate(items, sig, ref, lookup):
    h, q, d, ops, g = items
    if (
        any(
            r["rank"] != h["rank"] or r["input"]["height_draw"] != sig["height_draw"]
            for r in items[1:]
        )
        or g["input"][draw.STUDY] != sig[draw.STUDY]
        or ops["input"]["incident_transfer"] != sig["incident_transfer"]
    ):
        raise ValueError("Mismatched provenance")
    out = {k: g[k] for k in ("unseen", "novel")}
    out["previous"] = g["scores"]["height_median"]["side"]
    p = h["plans"]["height"]
    target = ordered.annotated(
        ordered.structure(json.loads(ref["geometry_text"])),
        truth=ordered.expected(*ordered.reference(ref)),
    )
    for arm in ARMS:
        k = arm + "_layout"
        grade = g["scores"][k]
        if grade["side"]:
            parts = ordered.rings(
                ordered.annotated(ordered.named(p), ops=ops["commands"][k]), True
            )
            groups = groups_for(p, q, d, ops["commands"], arm, lookup)
            out[arm] = audit(
                parts, ordered.rings(target, True), groups, grade["signed"]
            )
    return out


def tables(rows):
    results = []
    for g, n in (("all", 500), ("unseen", 111), ("novel", 42)):
        sub = [r for r in rows if g == "all" or r[g]]
        if len(sub) != n:
            raise ValueError("Cohort changed")
        for arm in ARMS:
            for new in (0, 1):
                s = [r[arm] for r in sub if arm in r and not (new and r["previous"])]
                results.append(
                    dict(
                        group=g,
                        arm=arm,
                        new=new,
                        directed=len(s),
                        layout=sum(r["misses"] == 0 for r in s),
                        **{k: sum(r[k] is not None for r in s) for k in MODES},
                        one=sum(r["shared"] == 1 for r in s),
                        multiple=sum((r["shared"] or 0) > 1 for r in s),
                    )
                )
    return {"incident_witness_scores.csv": results}


def run(root, paired, refs, data, full, published):
    torch.set_num_threads(1)
    cfg = read(root / measure.base.STUDY / "protocol.json")
    path = root / "regional_fit/all/done.json"
    prior = read(root / measure.STUDY / "protocol.json")
    if not (
        cfg["paired"] == digest(paired / "paired.json")
        and cfg["refs"] == digest(refs)
        and cfg["code"] == digest(Path(measure.base.__file__))
        and digest(path) == measure.base.pred.pred.base.fit.FIT
        and prior["training"] == digest(data / "protocol.json")
        and prior["code"] == digest(Path(measure.__file__))
    ):
        raise ValueError("S460 inputs changed")
    model = read(path)
    lookup = (
        measure.dictionary(model, data, paired, cfg),
        measure.archive.pred.decoder(model).offsets,
    )
    records = read(root / draw.STUDY / "protocol.json")["archives"]
    archives = {
        k: records[k] for k in ("height_draw", "bundle_success", "incident_transfer")
    }
    archives[draw.STUDY] = (
        "44bebef0cdb95dbeafe07971321ac7c870f561a6492c0d91d229fcaee40c1185"
    )
    archives["incident_amounts_grade"] = (
        "a00386bd616d0519a086e4238867a0955d363d5f180b0d6bc5b85867320e9cd4"
    )
    cohort = ordered.cohort(paired, refs)
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "paired": cfg["paired"],
        "refs": cfg["refs"],
        "previous": digest(root / measure.STUDY / "protocol.json"),
        "archives": archives,
    }
    if full:
        store.old.base.check(root / STUDY, "first")
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(items, sig, cohort[i - 1], lookup),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs", "data"):
        p.add_argument(k, type=Path)
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
