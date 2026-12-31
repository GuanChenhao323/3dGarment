"""Complete the unresolved construction-cut checks using connected subsets."""

import argparse
import json
from pathlib import Path

from paired8_transfer import load_sources
from predict_stitch_program import digest, read
from seam_fragments import signature
from select_by_draft import draft
from stitch_topology import structure

from experiments.structure import audit_panel_quotient as prior
from experiments.structure import panel_partitions as solver

STUDY = "panel_partitions"
SPEC = Path("docs/panel-partitions.md")
HISTORY = "4f823a35f9dddf7f4fc4a1f13f84e39fe52d0c0c4df309b83316c64a7a7f7aea"
store = prior.store
old = prior.old
check = prior.check


def update(layout, target, r):
    a, b = (layout, target) if r["state"] == "under" else (target, layout)
    check(len(b[0]) > len(a[0]))
    small, large = prior.solver.graph(a), prior.solver.graph(b)
    kind, parts, count = solver.solve(small, large)
    if r["status"] == "yes":
        prior.solver.check(small, large, r["groups"])
        check(kind == "yes")
    return {
        **r,
        "previous": r["status"],
        "status": "search" if kind == "no" else kind,
        "visits": count,
        "groups": parts,
    }


def tables(rows):
    scores = prior.tables(rows)
    result = scores["panel_quotient.csv"]
    for row in result:
        q = [
            r["scores"][row["arm"]]
            for r in rows
            if row["group"] == "all" or r[row["group"]]
        ]
        sub = [r for r in q if row["range"] == "all" or r["state"] == row["range"]]
        row["prior_unknown"] = sum(r.get("previous") == "unresolved" for r in sub)
        row["new_positive"] = sum(
            r.get("previous") == "unresolved" and r["status"] == "yes" for r in sub
        )
        row["verified_positive"] = sum(r.get("previous") == "yes" for r in sub)
    return {
        "panel_partitions.csv": result,
        "panel_partitions_gate.csv": scores["panel_quotient_gate.csv"],
    }


def run(root, val, adr, refs, full, published):
    store.old.private(root)
    cfg = read(root / prior.STUDY / "protocol.json")
    hashes, get, _, cases, texts, ref = load_sources(val, adr, refs)
    check(
        cfg["drawings"] == hashes
        and cfg["refs"] == digest(refs)
        and cfg["code"] == digest(Path(prior.__file__))
    )
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "archives": {prior.STUDY: HISTORY, **cfg["archives"]},
        "modules": [
            digest(Path(x.__file__))
            for x in (old, old.level, solver, prior, prior.solver, store)
        ],
        "helpers": signature(
            (
                "paired8_transfer",
                "select_by_draft",
                "score_stitch_program",
                "paired_endpoint",
                "stitch_topology",
                "audit_realized_graphs",
                "score_anonymous_beam",
            )
        ),
        "refs": cfg["refs"],
        "drawings": hashes,
    }

    def calculate(i, items, sig):
        hist, _, occ, base = items
        j = i - 1
        check(all(hist["input"][k] == sig[k] for k in cfg["archives"]))
        out = {}
        for k in old.ARMS:
            r = hist["scores"][k]
            if r.get("status") in ("yes", "unresolved"):
                _, _, q = get(i)
                check(
                    q == occ["source8"] and cases[j]["design_id"] == ref[j]["design_id"]
                )
                target = structure(json.loads(ref[j]["geometry_text"]))
                layout = (
                    old.level.named(base["plans"]["joint"])
                    if k == "joint"
                    else draft(texts[k][j], k)
                )
                out[k] = update(layout, target, r)
            else:
                out[k] = {**r, "visits": 0}
        return {**{k: hist[k] for k in old.GROUPS if k != "all"}, "scores": out}

    if full:
        store.old.base.check(root / STUDY, "first")
    store.stage(root, STUDY, tag, full, published, calculate, tables)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "val", "adr", "refs"):
        cli.add_argument(k, type=Path)
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
