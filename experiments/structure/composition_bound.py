"""Exhaust training-half combinations at each of three placement boundaries."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import networkx as nx
from audit_sewn_order import incidence, sewn
from audit_stitch_novelty import records
from boundary_bundles import compile_actions, encode
from predict_stitch_program import digest, read
from score_anonymous_beam import shape
from seam_fragments import signature
from stitch_topology import contour_key, structure

from experiments.structure import draw_supervision as store
from experiments.structure import grade_composition as grade
from experiments.structure import spatial_composition as mix
from sewable.gen.train import target_of

STUDY = "composition_bound"
CUTS = (1, 2, 3)
FIELDS = ("graph", "named", "signed", "exact")


def degrees(row):
    return tuple(sorted(sum(v) for k, v in row.items() if len(k) == 1))


def index(rows, lower):
    by_key = defaultdict(list)
    halves = []
    for i, r in enumerate(rows):
        cross = mix.interface(r, lower)
        u, l = mix.combine(r, {}, lower), mix.combine({}, r, lower)
        halves.append((cross, degrees(u), mix.named(u), mix.named(l)))
        by_key[cross, degrees(l)].append(i)
    return rows, lower, halves, by_key


def products(idx, d):
    rows, lower, halves, by_key = idx
    total = Counter(d)
    residuals = {}
    for i, (cross, degree, u, l) in enumerate(halves):
        if degree not in residuals:
            count = Counter(degree)
            residuals[degree] = (
                tuple(sorted((total - count).elements())) if count <= total else None
            )
        remaining = residuals[degree]
        if remaining is None:
            continue
        for j in by_key.get((cross, remaining), ()):
            if u == halves[j][2] or l == halves[j][3]:
                continue
            a = mix.combine(rows[i], rows[j], lower)
            b = mix.combine(rows[j], rows[i], lower)
            if not any(len(k) == 2 for k in b):
                continue
            if any(
                sum(1 + len(v) for k, v in r.items() if len(k) == 1) > 320
                for r in (a, b)
            ):
                continue
            yield i, j, a, b


def search(idx, target, raw):
    target_graph = incidence(target)
    target_order = sewn(target, True)
    target_shape = contour_key(*target)
    target_name = mix.named(raw)
    if degrees(raw) != tuple(sorted(dict(target_graph.degree()).values())):
        raise ValueError("Changed degrees")
    witnesses = {}
    seen = set()
    comparisons = 0
    valid = 0
    for i, j, a, b in products(idx, degrees(raw)):
        comparisons += 1
        key = tuple(sorted(a.items()))
        if key in seen:
            continue
        try:
            act = compile_actions(a)
            compile_actions(b)
        except ValueError as e:
            if str(e) != "Too many open seams":
                raise
            continue
        seen.add(key)
        valid += 1
        graph = shape(act)
        if not nx.is_isomorphic(incidence(graph), target_graph):
            continue
        flags = {
            "graph": True,
            "named": mix.named(a) == target_name,
            "signed": sewn(graph, True) == target_order,
            "exact": contour_key(*graph) == target_shape,
        }
        for field, ok in flags.items():
            if ok:
                witnesses.setdefault(field, [i + 1, j + 1])
        if len(witnesses) == len(FIELDS):
            break
    return {"witness": witnesses, "tested_pairs": comparisons, "distinct": valid}


def tables(rows):
    part = [r for r in rows if r["novel"]]
    if len(part) != 42:
        raise ValueError("Population drift")
    table = []
    for group in ("all", "exposed", "absent"):
        keep = [
            r
            for r in part
            if group == "all" or (r["source_graph"] == "absent") == (group == "absent")
        ]
        for c in ("1", "2", "3", "union"):

            def hits(r, c=c):
                return {
                    f
                    for cut, d in r["cuts"].items()
                    if c in ("union", cut)
                    for f in d["witness"]
                }

            table.append(
                {
                    "group": group,
                    "cut": c,
                    "n": len(keep),
                    **{k: sum(k in hits(r) for r in keep) for k in FIELDS},
                }
            )
    return {"composition_bound.csv": table}


def run(root, paired, refs, archive, full, published):
    src = read(root / grade.STUDY / "protocol.json")
    fit = root / grade.pred.train.STUDY / "all/done.json"
    base = root / "regional_fit/all/done.json"
    raw = paired / "geometry.train.jsonl"
    if (
        digest(raw) != read(paired / "paired.json")["train"]["geometry"]["sha256"]
        or digest(paired / "paired.json") != src["paired"]
        or digest(refs) != src["refs"]
        or digest(fit) != src["training"]
        or digest(base) != grade.pred.train.height.FIT
    ):
        raise ValueError("Changed inputs")
    keys = list(map(tuple, read(base)["keys"]))
    bands = read(fit)["bands"]
    pop = store.old.cohort(paired, refs)
    rows = []
    for v in records(raw):
        if v["split"] != "train":
            raise ValueError("Not training")
        rows.append(encode(json.loads(target_of(v))))
    if len(rows) != 10000:
        raise ValueError("Wrong training size")

    # Pre-test small real exchanges on the 128-row prefix before full indexing.
    def build(seq):
        return {
            str(c): index(seq, {k: t >= c for k, t in zip(keys, bands, strict=True)})
            for c in CUTS
        }

    pilot = build(rows[:128])
    for idx in pilot.values():
        for _, _, a, b in products(idx, degrees(rows[0])):
            compile_actions(a)
            compile_actions(b)
            break
    indices = build(rows)

    def process(i, items, sig):
        entry = items[0]
        result = {k: entry[k] for k in ("novel", "source_graph")}
        if entry["novel"]:
            obj = json.loads(pop[i - 1]["geometry_text"])
            target = structure(obj)
            r = grade.reference_layout(obj)
            cuts = {c: search(idx, target, r) for c, idx in indices.items()}
            w = cuts["2"]["witness"]
            if (entry["source_graph"] != "absent" and "graph" not in w) or (
                entry["source_graph"] == "named" and "named" not in w
            ):
                raise ValueError("Missed a recorded product")
            result["cuts"] = cuts
        return result

    # The first eight do not necessarily contain a new graph.
    archive_index = store.old.bind(root / grade.STUDY, archive)
    verified = 0
    for i in range(1, 501):
        entry = store.old.checked(root / grade.STUDY, archive_index, i)
        if entry["novel"]:
            test = process(i, [entry], None)
            if test != process(i, [entry], None):
                raise ValueError("Unstable prefix")
            verified += 1
            if verified == 4:
                break
    if verified != 4:
        raise ValueError("Missing novel pilot")
    tag = {
        "archives": {grade.STUDY: archive},
        "code": digest(Path(__file__)),
        "mix": digest(Path(mix.__file__)),
        "training": src["training"],
        "refs": src["refs"],
        "helpers": signature(
            (
                "anonymous_pattern",
                "audit_sewn_order",
                "boundary_bundles",
                "score_anonymous_beam",
                "stitch_topology",
            )
        ),
    }
    if full:
        store.old.base.check(root / STUDY, "first")
    store.stage(root, STUDY, tag, full, published, process, tables)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "paired", "refs"):
        p.add_argument(name, type=Path)
    p.add_argument("archive")
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
