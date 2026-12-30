"""Check irreducible outline errors in both 8B drafts before any seam solve."""

import argparse
from pathlib import Path

import numpy as np
from paired8_transfer import load_sources
from predict_stitch_program import digest, read
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from select_by_draft import draft

from experiments.structure import audit_panel_copy as old
from experiments.structure import outline_width as width
from sewable.core import geometry

ARMS = old.ARMS
GROUPS = old.base.GROUPS
store = old.store
check = old.check
SPEC = Path("docs/outline-width.md")
STUDY = "outline_width"
PREV = "4fc159b4b71c48813b20563635dd3f0b98c47f035c3dd4b1f8ab5995030b3b18"
HS = (3, 10, 20)
METHODS = ("rigid", "scale")


def sizes(p):
    return [len(v.edges) for v in p.panels.values()]


def assess(text, k, target, dst, prior):
    graph = draft(text, k)
    count = prior["count"]
    check((graph is None) == (count == "reject"))
    if graph is None:
        return {"count": count}
    p = parse_output(text, k)[0]
    src = width.inventory(p)
    a, b = sizes(p), sizes(target)
    check(
        a == list(graph[0].values())
        and count
        == ("equal" if len(a) == len(b) else "under" if len(a) < len(b) else "over")
    )
    absent = [j for j, n in enumerate(b) if n not in set(a)]
    check(len(absent) == prior["modes"]["sizes"]["missing"])
    blocks = {}
    for h in HS:
        raw, scaled = width.candidates(src, dst, h)
        check(np.all(raw <= scaled))
        for m, ok in zip(METHODS, (raw, scaled), strict=True):
            hit = np.flatnonzero(~ok.any(axis=1)).tolist()
            if h != HS[0]:
                check(set(hit) <= set(blocks[m + str(HS[HS.index(h) - 1])]))
            blocks[m + str(h)] = hit
    return {"count": count, "absent": absent, "blocks": blocks}


def compute(i, items, src):
    previous, base = items
    get, _, cases, texts, refs = src
    j = i - 1
    _, _, q = get(i)
    check(q == base["source8"] and cases[j]["design_id"] == refs[j]["design_id"])
    target, _ = reference(refs[j])
    dst = width.inventory(target)
    out = {k: assess(texts[k][j], k, target, dst, previous["result"][k]) for k in ARMS}
    return {
        **{g: previous[g] for g in GROUPS if g != "all"},
        "panels": len(target.panels),
        "out": out,
    }


def wrong(r):
    return r["count"] in ("under", "over")


def tables(rows):
    totals = []
    pairs = []
    for g, n in GROUPS.items():
        pop = [r for r in rows if g == "all" or r[g]]
        check(len(pop) == n)
        for h in HS:
            for m in METHODS:
                key = m + str(h)
                for k in ARMS:
                    pts = [(r["out"][k], r["panels"]) for r in pop]
                    valid = [(v, b) for v, b in pts if v["count"] != "reject"]
                    errors = [(v, b) for v, b in valid if wrong(v)]
                    for scope, part in (
                        ("all", valid),
                        ("wrong", errors),
                        ("absent", [(v, b) for v, b in errors if v["absent"]]),
                    ):
                        hits = [set(v["blocks"][key]) for v, b in part]
                        lost = [
                            z.intersection(v["absent"])
                            for z, (v, b) in zip(hits, part, strict=True)
                        ]
                        totals.append(
                            {
                                "group": g,
                                "arm": k,
                                "mm": h,
                                "mode": m,
                                "scope": scope,
                                "n": n,
                                "rejected": n - len(valid),
                                "valid_subset": len(part),
                                "blocked": sum(bool(v) for v in hits),
                                "targets": sum(b for v, b in part),
                                "excluded": sum(map(len, hits)),
                                "missing_sizes": sum(len(v["absent"]) for v, b in part),
                                "missing_blocked": sum(bool(v) for v in lost),
                                "missing_excluded": sum(map(len, lost)),
                            }
                        )
                valid = [
                    tuple(r["out"][k] for k in ARMS)
                    for r in pop
                    if all(r["out"][k]["count"] != "reject" for k in ARMS)
                ]
                joint = [(x, y) for x, y in valid if wrong(x) and wrong(y)]
                sets = [
                    (set(x["blocks"][key]), set(y["blocks"][key])) for x, y in joint
                ]
                pairs.append(
                    {
                        "group": g,
                        "mm": h,
                        "mode": m,
                        "n": n,
                        "both_valid": len(valid),
                        "both_wrong": len(joint),
                        "geometry": sum(bool(x) for x, y in sets),
                        "program": sum(bool(y) for x, y in sets),
                        "each": sum(bool(x and y) for x, y in sets),
                        "union_blocked": sum(bool(x & y) for x, y in sets),
                        "targets": sum(len(x & y) for x, y in sets),
                    }
                )
    return {"outline_width.csv": totals, "outline_width_pairs.csv": pairs}


def prepare(root, val, adr, refs):
    store.old.private(root)
    cfg = read(root / old.base.STUDY / "protocol.json")
    hashes, *src = load_sources(val, adr, refs)
    check(
        cfg["drawings"] == hashes
        and cfg["refs"] == digest(refs)
        and read(root / old.STUDY / "protocol.json")["code"]
        == digest(Path(old.__file__))
    )
    return {
        "spec": digest(SPEC),
        "code": digest(Path(__file__)),
        "archives": {old.STUDY: PREV, old.base.STUDY: old.prior.SOURCE},
        "refs": digest(refs),
        "validation": cfg["validation"],
        "modules": [digest(Path(k.__file__)) for k in (geometry, old, width, store)],
        "helpers": signature(
            (
                "paired8_transfer",
                "select_by_draft",
                "score_stitch_program",
                "stitch_topology",
                "paired_endpoint",
            )
        ),
    }, src


def run(root, val, adr, refs, full, published):
    tag, src = prepare(root, val, adr, refs)
    if full:
        store.old.base.check(root / STUDY, "first")

    def audit(i, items, sig):
        check(items[0]["input"][old.base.STUDY] == sig[old.base.STUDY])
        return compute(i, items, src)

    store.stage(root, STUDY, tag, full, published, audit, tables)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "val", "adr", "refs"):
        p.add_argument(k, type=Path)
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
