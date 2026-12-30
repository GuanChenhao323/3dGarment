"""Audit nested contact and seam topology on Joint and sealed alternative lists."""

import argparse
import json
from pathlib import Path

import networkx as nx
from audit_ordered_instructions import named
from audit_sewn_order import sewn
from audit_stitch_novelty import records
from predict_stitch_program import digest, read
from seam_fragments import signature
from stitch_topology import contour_key, structure

from experiments.structure import grade_linked_layouts as prev
from experiments.structure import neighborhood_exact as iso
from sewable.gen.train import target_of

SPEC = Path("docs/connectivity-levels.md")
STUDY = "connectivity_levels"
FIELDS = (
    "panels",
    "external_count",
    "external",
    "self_contacts",
    "incidence",
    "oriented",
    "exact",
)
store = prev.store
pred = prev.pred
parent = prev.parent


class Registry:
    def __init__(self):
        self.graphs = iso.Refined()
        self.cache = {}
        self.seen = [set() for _ in FIELDS]

    def keys(self, data):
        sizes, seams = data
        links = tuple(sorted(tuple(sorted((a[0], b[0]))) for a, b, _ in seams))
        roster = tuple(sorted(sizes))
        if (roster, links) not in self.cache:
            contacts = sorted(set(links))
            external = [e for e in contacts if e[0] != e[1]]
            self.cache[roster, links] = (
                len(sizes),
                (len(sizes), len(external)),
                *(self.graphs.graph_id(sizes, g) for g in (external, contacts, links)),
            )
        return (*self.cache[roster, links], sewn(data, True), contour_key(*data))

    def add(self, data):
        for v, s in zip(self.keys(data), self.seen, strict=True):
            s.add(v)

    def support(self, keys):
        return values([v in s for v, s in zip(keys, self.seen, strict=True)])


def values(bits):
    if len(bits) != len(FIELDS) or bits != sorted(bits, reverse=True):
        raise ValueError("Non-nested match")
    return dict(zip(FIELDS, map(int, bits), strict=True))


def compare(a, b):
    return values([x == y for x, y in zip(a, b, strict=True)])


def training(paired):
    out = Registry()
    for n, row in enumerate(records(paired / "geometry.train.jsonl"), 1):
        if row["split"] != "train":
            raise ValueError("Wrong split")
        out.add(structure(json.loads(target_of(row))))
    if n != 10000:
        raise ValueError("Incomplete training roster")
    print("training", n, list(map(len, out.seen)), flush=True)
    return out


def assess(items, sig, ref, reg):
    control, hist, *extra = items
    key = pred.prior.STUDY
    if hist["input"][key] != sig[key]:
        raise ValueError("Changed source")
    t = reg.keys(structure(json.loads(ref["geometry_text"])))
    support = reg.support(t)
    if bool(support["incidence"]) == bool(hist["novel"]):
        raise ValueError("Novel graph mismatch")

    def score(p):
        return compare(reg.keys(named(p)), t) if "actions" in p else values([False] * 7)

    first = score(control["plans"]["joint"])

    def check(a, b):
        if any(a[k] != b[k] for k in FIELDS[4:]):
            raise ValueError("Incompatible score")

    check(first, hist["results"]["joint"])
    missing = not hist["results"]["any"]["incidence"]
    result = {"training": support, "joint": first}
    if extra:
        plans, grades = extra
        if (
            plans["input"][key] != sig[key]
            or grades["input"][pred.STUDY] != sig[pred.STUDY]
            or grades["input"][parent.old.STUDY] != sig[parent.old.STUDY]
        ):
            raise ValueError("Reordered results")
        for arm in pred.ARMS:
            scores = [first]
            for p, g in zip(
                plans["lists"][arm], grades["alternatives"][arm], strict=True
            ):
                z = score(p)
                check(z, g)
                scores.append(z)
            result[arm] = {k: max(z[k] for z in scores) for k in FIELDS}
            check(result[arm], grades["results"][arm])
    return {
        "novel": hist["novel"],
        "unseen": hist["unseen"],
        "missing": missing,
        "novel_missing": bool(hist["novel"] and missing),
        "external_new": not support["external"],
        "results": result,
    }


def tables(rows):
    counts = []
    for g, n in {**prev.GROUPS, "external_new": None}.items():
        sub = [r for r in rows if g == "all" or r[g]]
        if n is not None and len(sub) != n:
            raise ValueError("Group drift")
        for k in rows[0]["results"]:
            counts.append(
                {
                    "group": g,
                    "arm": k,
                    "n": len(sub),
                    **{m: sum(r["results"][k][m] for r in sub) for m in FIELDS},
                }
            )
    return {
        "connectivity_lists.csv"
        if "ranked" in rows[0]["results"]
        else "connectivity_joint.csv": counts
    }


def run(root, paired, refs, receipt, full, published):
    orig = read(root / parent.old.STUDY / "protocol.json")
    if (
        orig["paired"] != digest(paired / "paired.json")
        or orig["refs"] != digest(refs)
        or digest(paired / "geometry.train.jsonl")
        != read(paired / "paired.json")["train"]["geometry"]["sha256"]
    ):
        raise ValueError("Different inputs")
    arcs = {pred.prior.STUDY: pred.CONTROL, parent.old.STUDY: parent.SOURCE}
    study = STUDY
    if receipt:
        study += "_lists"
        src = read(root / prev.STUDY / "protocol.json")
        if (
            src["code"] != digest(Path(prev.__file__))
            or src["refs"] != orig["refs"]
            or src["paired"] != orig["paired"]
        ):
            raise ValueError("Different linked lists")
        arcs.update({pred.STUDY: src["archives"][pred.STUDY], prev.STUDY: receipt})
    tag = {
        "spec": digest(SPEC),
        "code": digest(Path(__file__)),
        "archives": arcs,
        "paired": orig["paired"],
        "refs": orig["refs"],
        "modules": [digest(Path(m.__file__)) for m in (iso, prev, store)],
        "networkx": nx.__version__,
        "helpers": signature(
            (
                "audit_realized_graphs",
                "audit_sewn_order",
                "audit_stitch_novelty",
                "stitch_topology",
            )
        ),
    }
    if full:
        store.old.base.check(root / study, "first")
    reg = training(paired)
    pop = store.old.cohort(paired, refs)
    store.stage(
        root,
        study,
        tag,
        full,
        published,
        lambda i, items, sig: assess(items, sig, pop[i - 1], reg),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--receipt")
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
